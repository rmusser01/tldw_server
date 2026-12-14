package guest

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
)

// countedConn reports duplicate closes, and can turn orderly peer EOF into a reset.
type countedConn struct {
	net.Conn
	closes atomic.Int32
	reset  bool
}

func (c *countedConn) Close() error {
	c.closes.Add(1)
	return c.Conn.Close()
}

func (c *countedConn) Read(p []byte) (int, error) {
	n, err := c.Conn.Read(p)
	if c.reset && errors.Is(err, io.EOF) {
		err = syscall.ECONNRESET
	}
	return n, err
}

type guestDialFunc func(context.Context, uint32) (io.ReadWriteCloser, error)

func (f guestDialFunc) Dial(ctx context.Context, port uint32) (io.ReadWriteCloser, error) {
	return f(ctx, port)
}

func startGuestClient(t *testing.T, dialer vsockDialer, timeout time.Duration) (context.CancelFunc, <-chan error, string) {
	t.Helper()
	root := t.TempDir()
	server, err := NewServer(root)
	if err != nil {
		t.Fatal(err)
	}
	client := VSockClient{
		cfg:    VSockClientConfig{VMID: "guest-test", WorkspaceRoot: root, ReconnectDelay: time.Millisecond, HandshakeTimeout: timeout},
		dialer: dialer,
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	done := make(chan error, 1)
	go func() { done <- client.Run(ctx, server) }()
	return cancel, done, root
}

func guestPipe(t *testing.T) (*countedConn, net.Conn) {
	t.Helper()
	guest, host := net.Pipe()
	t.Cleanup(func() { host.Close(); guest.Close() })
	if err := host.SetDeadline(time.Now().Add(3 * time.Second)); err != nil {
		t.Fatal(err)
	}
	return &countedConn{Conn: guest}, host
}

func waitGuestExit(t *testing.T, done <-chan error) error {
	t.Helper()
	select {
	case err := <-done:
		return err
	case <-time.After(time.Second):
		t.Fatal("client remained blocked")
	}
	return nil
}

func guestHello(t *testing.T, host net.Conn, kind string) (*bufio.Reader, HandshakeAck) {
	t.Helper()
	reader := bufio.NewReader(host)
	var hello HandshakeRequest
	if err := decodeLine(reader, &hello); err != nil {
		t.Fatal(err)
	}
	if hello.Type != kind {
		t.Fatalf("got %q, want %q", hello.Type, kind)
	}
	return reader, HandshakeAck{ProtocolVersion: ProtocolVersion, RequestID: hello.RequestID, Type: kind + "_ack", Status: "accepted", VMID: hello.VMID}
}

// Send two ordered heartbeat IDs so a replay of the first is also observable.
func serveGuestPeer(t *testing.T, host net.Conn, root, kind string, split int) {
	t.Helper()
	reader, ack := guestHello(t, host, kind)
	if err := writeJSONLine(host, ack); err != nil {
		t.Fatal(err)
	}
	var ready ReadyRequest
	if err := decodeLine(reader, &ready); err != nil {
		t.Fatal(err)
	}
	payload, err := json.Marshal(ReadyResponse{ProtocolVersion: ProtocolVersion, RequestID: ready.RequestID, Status: "ready", WorkspaceRoot: root})
	if err != nil {
		t.Fatal(err)
	}
	batch := append(payload, '\n')
	for _, id := range []string{"first", "second"} {
		frame, err := json.Marshal(HeartbeatRequest{ProtocolVersion: ProtocolVersion, Type: "heartbeat", RequestID: id, VMID: ack.VMID})
		if err != nil {
			t.Fatal(err)
		}
		batch = append(append(batch, frame...), '\n')
	}
	if split != 0 {
		boundary := len(payload) + 1 + split
		if _, err := host.Write(batch[:boundary]); err != nil {
			t.Fatal(err)
		}
		batch = batch[boundary:]
	}
	if _, err := host.Write(batch); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"first", "second"} {
		var response HeartbeatResponse
		if err := decodeLine(reader, &response); err != nil {
			t.Fatal(err)
		}
		if response.RequestID != id || response.Status != "alive" {
			t.Fatalf("unexpected heartbeat %#v", response)
		}
	}
}

func TestGuestVSockBufferedReadyAndIdleCancellation(t *testing.T) {
	for _, tt := range []struct {
		name  string
		split int
		reset bool
	}{
		{"coalesced", 0, false}, {"partial-ack", -3, false}, {"partial-request", 4, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			first, host1 := guestPipe(t)
			first.reset = tt.reset
			next, host2 := guestPipe(t)
			dialer := &recordingDialer{conns: []io.ReadWriteCloser{first, next}}
			cancel, done, root := startGuestClient(t, dialer, time.Second)
			serveGuestPeer(t, host1, root, "handshake", tt.split)
			host1.Close()
			serveGuestPeer(t, host2, root, "reconnect", tt.split)
			cancel()
			if err := waitGuestExit(t, done); err != nil {
				t.Fatal(err)
			}
			if first.closes.Load() != 1 || next.closes.Load() != 1 || len(dialer.ports) != 2 {
				t.Fatalf("first closes %d, second closes %d, dials %d", first.closes.Load(), next.closes.Load(), len(dialer.ports))
			}
		})
	}
}

func TestGuestVSockSilentHandshakeExpires(t *testing.T) {
	for _, stage := range []string{"handshake", "ready"} {
		t.Run(stage, func(t *testing.T) {
			guest, host := guestPipe(t)
			_, done, _ := startGuestClient(t, &recordingDialer{conns: []io.ReadWriteCloser{guest}}, 100*time.Millisecond)
			reader, ack := guestHello(t, host, "handshake")
			if stage == "ready" {
				if err := writeJSONLine(host, ack); err != nil {
					t.Fatal(err)
				}
				var ready ReadyRequest
				if err := decodeLine(reader, &ready); err != nil {
					t.Fatal(err)
				}
			}
			if err := waitGuestExit(t, done); !errors.Is(err, context.DeadlineExceeded) {
				t.Fatalf("expected setup deadline, got %v", err)
			}
			if guest.closes.Load() != 1 {
				t.Fatalf("close count %d", guest.closes.Load())
			}
		})
	}
}

func TestGuestVSockRetryBeforeReady(t *testing.T) {
	interrupted, host1 := guestPipe(t)
	ready, host2 := guestPipe(t)
	attempts := 0
	dialer := guestDialFunc(func(ctx context.Context, port uint32) (io.ReadWriteCloser, error) {
		attempts++
		switch attempts {
		case 1:
			return nil, syscall.ECONNREFUSED
		case 2:
			return interrupted, nil
		case 3:
			return ready, nil
		default:
			return nil, errors.New("unexpected additional attempt")
		}
	})
	cancel, done, root := startGuestClient(t, dialer, time.Second)
	guestHello(t, host1, "handshake")
	host1.Close()
	serveGuestPeer(t, host2, root, "handshake", 0)
	cancel()
	if err := waitGuestExit(t, done); err != nil {
		t.Fatal(err)
	}
	if attempts != 3 || interrupted.closes.Load() != 1 || ready.closes.Load() != 1 {
		t.Fatal("unexpected attempts or closes")
	}
}

func TestGuestVSockDoesNotRetryRejectedGreetings(t *testing.T) {
	for _, tt := range []struct {
		want   string
		change func(*HandshakeAck)
	}{
		{"protocol mismatch", func(a *HandshakeAck) { a.ProtocolVersion = "other" }},
		{"request id mismatch", func(a *HandshakeAck) { a.RequestID = "unknown" }},
		{"not accepted", func(a *HandshakeAck) { a.Status = "rejected" }},
		{"vm mismatch", func(a *HandshakeAck) { a.VMID = "another-vm" }},
	} {
		t.Run(tt.want, func(t *testing.T) {
			guest, host := guestPipe(t)
			dialer := &recordingDialer{conns: []io.ReadWriteCloser{guest}}
			_, done, _ := startGuestClient(t, dialer, time.Second)
			_, ack := guestHello(t, host, "handshake")
			tt.change(&ack)
			if err := writeJSONLine(host, ack); err != nil {
				t.Fatal(err)
			}
			if err := waitGuestExit(t, done); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("got %v", err)
			}
			if len(dialer.ports) != 1 || guest.closes.Load() != 1 {
				t.Fatal("rejection retried or did not close")
			}
		})
	}
}

func TestGuestVSockDialHonorsSetupBudget(t *testing.T) {
	dialer := guestDialFunc(func(ctx context.Context, _ uint32) (io.ReadWriteCloser, error) {
		if _, ok := ctx.Deadline(); !ok {
			return nil, errors.New("missing setup deadline")
		}
		<-ctx.Done()
		return nil, ctx.Err()
	})
	_, done, _ := startGuestClient(t, dialer, 50*time.Millisecond)
	if err := waitGuestExit(t, done); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected dial deadline, got %v", err)
	}
}

func TestGuestVSockExhaustsTransientRetries(t *testing.T) {
	attempts := 0
	dialer := guestDialFunc(func(context.Context, uint32) (io.ReadWriteCloser, error) {
		attempts++
		return nil, syscall.ECONNREFUSED
	})
	_, done, _ := startGuestClient(t, dialer, time.Second)
	if err := waitGuestExit(t, done); !errors.Is(err, syscall.ECONNREFUSED) {
		t.Fatalf("wrong final error %v", err)
	}
	if attempts != 4 {
		t.Fatalf("got %d attempts, want initial dial plus three retries", attempts)
	}
}
