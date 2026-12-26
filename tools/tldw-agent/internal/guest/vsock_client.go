package guest

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"sync"
	"syscall"
	"time"
)

const defaultGuestVersion = "dev"

const (
	defaultHandshakeTimeout = 5 * time.Second
	defaultReconnectDelay   = 250 * time.Millisecond
	maxReconnectDelay       = 2 * time.Second
	maxTransportRetries     = 3
)

type VSockClientConfig struct {
	VMID             string
	ConnectionToken  string
	HostPort         uint32
	WorkspaceRoot    string
	GuestVersion     string
	ReconnectDelay   time.Duration
	HandshakeTimeout time.Duration
}

type vsockDialer interface {
	Dial(ctx context.Context, port uint32) (io.ReadWriteCloser, error)
}

type systemVSockDialer struct{}

func (d systemVSockDialer) Dial(ctx context.Context, port uint32) (io.ReadWriteCloser, error) {
	return dialVSockConnection(ctx, port)
}

type VSockClient struct {
	cfg    VSockClientConfig
	dialer vsockDialer
}

func NewVSockClientFromEnv() (*VSockClient, error) {
	cfg, err := loadVSockClientConfigFromEnv()
	if err != nil {
		return nil, err
	}
	return &VSockClient{
		cfg:    cfg,
		dialer: systemVSockDialer{},
	}, nil
}

func ShouldUseVSockMode() bool {
	return os.Getenv("TLDW_AGENT_GUEST_HOST_VSOCK_PORT") != ""
}

// Run reconnects a ready guest without replaying any command from a lost stream.
func (c *VSockClient) Run(ctx context.Context, server *Server) error {
	reconnect := false
	failures := 0
	ctxExitErr := func() error {
		if reconnect && errors.Is(ctx.Err(), context.Canceled) {
			return nil
		}
		return ctx.Err()
	}
	for {
		if ctx.Err() != nil {
			return ctxExitErr()
		}
		ready, err := c.runConnection(ctx, server, reconnect)
		reconnect = reconnect || ready
		if ctx.Err() != nil {
			return ctxExitErr()
		}

		delay := c.cfg.ReconnectDelay
		if delay <= 0 {
			delay = defaultReconnectDelay
		}
		// Clean EOF after ready is a normal host reconnect. A protocol rejection
		// or an exhausted setup deadline must surface to the guest supervisor.
		if err == nil {
			failures = 0
		} else {
			if !transientVSockError(err) || failures >= maxTransportRetries {
				return err
			}
			delay = min(delay, maxReconnectDelay) << failures
			failures++
		}
		timer := time.NewTimer(min(delay, maxReconnectDelay))
		select {
		case <-ctx.Done():
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
			return ctxExitErr()
		case <-timer.C:
		}
	}
}

func transientVSockError(err error) bool {
	for _, cause := range []error{
		io.EOF, io.ErrUnexpectedEOF, io.ErrClosedPipe, syscall.EPIPE, syscall.EINTR,
		syscall.ECONNRESET, syscall.ECONNABORTED, syscall.ECONNREFUSED, syscall.ENOTCONN,
		syscall.ETIMEDOUT, syscall.EHOSTUNREACH, syscall.ENETUNREACH,
	} {
		if errors.Is(err, cause) {
			return true
		}
	}
	return false
}

// runConnection owns one descriptor. Close wakes blocked I/O on both net.Pipe
// and the nonblocking Linux socket registered with Go's runtime poller.
func (c *VSockClient) runConnection(ctx context.Context, server *Server, reconnect bool) (bool, error) {
	timeout := c.cfg.HandshakeTimeout
	if timeout <= 0 {
		timeout = defaultHandshakeTimeout
	}
	setup, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	conn, err := c.dialer.Dial(setup, c.cfg.HostPort)
	if err != nil {
		return false, err
	}
	closeConn := sync.OnceFunc(func() { _ = conn.Close() })
	defer closeConn()
	stopSetup := context.AfterFunc(setup, closeConn)
	reader, err := c.primeConnection(setup, conn, server, reconnect)
	stopSetup()
	if setup.Err() != nil {
		return false, setup.Err()
	}
	if err != nil {
		return false, err
	}
	cancel()

	stop := context.AfterFunc(ctx, closeConn)
	defer stop()
	return true, server.ServeStream(reader, conn)
}

func (c *VSockClient) primeConnection(
	ctx context.Context,
	conn io.ReadWriteCloser,
	server *Server,
	reconnect bool,
) (*bufio.Reader, error) {
	reader := bufio.NewReader(conn)
	if reconnect {
		if err := c.sendReconnect(conn, reader); err != nil {
			return nil, err
		}
	} else {
		if err := c.sendHandshake(conn, reader); err != nil {
			return nil, err
		}
	}
	if err := c.sendReady(conn, reader, server); err != nil {
		return nil, err
	}
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	return reader, nil
}

func (c *VSockClient) sendHandshake(conn io.Writer, reader *bufio.Reader) error {
	requestID := newRequestID()
	if err := writeJSONLine(conn, HandshakeRequest{
		ProtocolVersion: ProtocolVersion,
		RequestID:       requestID,
		Type:            "handshake",
		VMID:            c.cfg.VMID,
		ConnectionToken: c.cfg.ConnectionToken,
		GuestVersion:    c.cfg.GuestVersion,
		WorkspaceRoot:   c.cfg.WorkspaceRoot,
		Capabilities:    guestCapabilities(),
	}); err != nil {
		return err
	}

	var response HandshakeAck
	if err := decodeLine(reader, &response); err != nil {
		return err
	}
	if response.ProtocolVersion != ProtocolVersion {
		return fmt.Errorf("handshake protocol mismatch: %s", response.ProtocolVersion)
	}
	if response.RequestID != requestID {
		return fmt.Errorf("handshake request id mismatch: %s", response.RequestID)
	}
	if response.Status != "accepted" {
		return fmt.Errorf("handshake not accepted: %s", response.Status)
	}
	if response.VMID != c.cfg.VMID {
		return fmt.Errorf("handshake vm mismatch: %s", response.VMID)
	}
	return nil
}

func (c *VSockClient) sendReconnect(conn io.Writer, reader *bufio.Reader) error {
	requestID := newRequestID()
	if err := writeJSONLine(conn, ReconnectRequest{
		ProtocolVersion: ProtocolVersion,
		RequestID:       requestID,
		Type:            "reconnect",
		VMID:            c.cfg.VMID,
		ConnectionToken: c.cfg.ConnectionToken,
	}); err != nil {
		return err
	}

	var response ReconnectAck
	if err := decodeLine(reader, &response); err != nil {
		return err
	}
	if response.ProtocolVersion != ProtocolVersion {
		return fmt.Errorf("reconnect protocol mismatch: %s", response.ProtocolVersion)
	}
	if response.RequestID != requestID {
		return fmt.Errorf("reconnect request id mismatch: %s", response.RequestID)
	}
	if response.Status != "accepted" {
		return fmt.Errorf("reconnect not accepted: %s", response.Status)
	}
	if response.VMID != c.cfg.VMID {
		return fmt.Errorf("reconnect vm mismatch: %s", response.VMID)
	}
	return nil
}

func (c *VSockClient) sendReady(conn io.Writer, reader *bufio.Reader, server *Server) error {
	requestID := newRequestID()
	if err := writeJSONLine(conn, ReadyRequest{
		ProtocolVersion: ProtocolVersion,
		RequestID:       requestID,
		Type:            "ready",
	}); err != nil {
		return err
	}

	var response ReadyResponse
	if err := decodeLine(reader, &response); err != nil {
		return err
	}
	if response.ProtocolVersion != ProtocolVersion {
		return fmt.Errorf("ready protocol mismatch: %s", response.ProtocolVersion)
	}
	if response.RequestID != requestID {
		return fmt.Errorf("ready request id mismatch: %s", response.RequestID)
	}
	if response.Status != "ready" {
		return fmt.Errorf("ready not accepted: %s", response.Status)
	}
	if response.WorkspaceRoot != server.session.Root() {
		return fmt.Errorf("workspace root mismatch: %s", response.WorkspaceRoot)
	}
	return nil
}

func guestCapabilities() []string {
	return []string{"exec", "output_cap_v1"}
}

func loadVSockClientConfigFromEnv() (VSockClientConfig, error) {
	portValue := os.Getenv("TLDW_AGENT_GUEST_HOST_VSOCK_PORT")
	if portValue == "" {
		return VSockClientConfig{}, errors.New("TLDW_AGENT_GUEST_HOST_VSOCK_PORT is required")
	}
	port, err := strconv.ParseUint(portValue, 10, 32)
	if err != nil {
		return VSockClientConfig{}, fmt.Errorf("parse TLDW_AGENT_GUEST_HOST_VSOCK_PORT: %w", err)
	}

	vmID := os.Getenv("TLDW_AGENT_GUEST_VM_ID")
	if vmID == "" {
		return VSockClientConfig{}, errors.New("TLDW_AGENT_GUEST_VM_ID is required")
	}
	connectionToken := os.Getenv("TLDW_AGENT_GUEST_CONNECTION_TOKEN")
	if connectionToken == "" {
		return VSockClientConfig{}, errors.New("TLDW_AGENT_GUEST_CONNECTION_TOKEN is required")
	}
	workspaceRoot := os.Getenv("TLDW_AGENT_GUEST_WORKSPACE_ROOT")
	if workspaceRoot == "" {
		return VSockClientConfig{}, errors.New("TLDW_AGENT_GUEST_WORKSPACE_ROOT is required")
	}
	guestVersion := os.Getenv("TLDW_AGENT_GUEST_VERSION")
	if guestVersion == "" {
		guestVersion = defaultGuestVersion
	}

	return VSockClientConfig{
		VMID:             vmID,
		ConnectionToken:  connectionToken,
		HostPort:         uint32(port),
		WorkspaceRoot:    workspaceRoot,
		GuestVersion:     guestVersion,
		ReconnectDelay:   defaultReconnectDelay,
		HandshakeTimeout: defaultHandshakeTimeout,
	}, nil
}

func newRequestID() string {
	return strconv.FormatInt(time.Now().UnixNano(), 10)
}

func decodeLine(reader *bufio.Reader, target any) error {
	line, err := reader.ReadBytes('\n')
	if err != nil {
		return err
	}
	return json.Unmarshal(line, target)
}

func writeJSONLine(writer io.Writer, value any) error {
	payload, err := json.Marshal(value)
	if err != nil {
		return err
	}
	payload = append(payload, '\n')
	_, err = writer.Write(payload)
	return err
}
