package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/tldw/tldw-agent/internal/config"
)

func awaitTransport[T any](t *testing.T, ch <-chan T) T {
	t.Helper()
	select {
	case v := <-ch:
		return v
	case <-time.After(2 * time.Second):
		t.Fatal("transport did not settle")
	}
	var zero T
	return zero
}

func TestTerminalFailureRetiresReaderAndPendingCalls(t *testing.T) {
	for _, kind := range []string{"decode", "response write", "cancel response write", "request write", "notification write"} {
		t.Run(kind, func(t *testing.T) {
			in, peer := io.Pipe()
			wire, out := io.Pipe()
			defer peer.Close()
			defer wire.Close()
			conn := NewConn(in, out)
			run := make(chan error, 1)
			go func() { run <- conn.Run() }()
			pending := make(chan error, 2)
			reader := bufio.NewReader(wire)
			for range 2 {
				go func() {
					_, err := conn.callRaw(context.Background(), "held", nil, func() { t.Error("observed an unanswered call") })
					pending <- err
				}()
				if _, err := ReadLineMessage(reader); err != nil {
					t.Fatal(err)
				}
			}
			if kind != "decode" {
				wire.Close()
			}
			switch kind {
			case "request write":
				if _, err := conn.Call(context.Background(), "next", nil); !errors.Is(err, io.ErrClosedPipe) {
					t.Fatalf("request lost its cause: %v", err)
				}
			case "notification write":
				if err := conn.Notify("session/update", nil); !errors.Is(err, io.ErrClosedPipe) {
					t.Fatalf("notification lost its cause: %v", err)
				}
			default:
				frame := []byte("{")
				if kind != "decode" {
					method := "test/request"
					if kind == "cancel response write" {
						method = "session/cancel"
					}
					frame = []byte(`{"jsonrpc":"2.0","id":7,"method":"` + method + `"}`)
				}
				if err := WriteLineMessage(peer, frame); err != nil {
					t.Fatal(err)
				}
			}
			cause := awaitTransport(t, run)
			var syntax *json.SyntaxError
			if kind == "decode" && !errors.As(cause, &syntax) {
				t.Fatalf("lost decode error: %v", cause)
			}
			if kind != "decode" && !errors.Is(cause, io.ErrClosedPipe) {
				t.Fatalf("lost write error: %v", cause)
			}
			_, future := conn.Call(context.Background(), "next", nil)
			for _, err := range []error{awaitTransport(t, pending), awaitTransport(t, pending), future} {
				if !errors.Is(err, ErrConnectionClosed) || !errors.Is(err, cause) {
					t.Errorf("wrong cause: %v", err)
				}
			}
			conn.pendingMu.Lock()
			defer conn.pendingMu.Unlock()
			if len(conn.pending) != 0 || len(conn.responseObservers) != 0 {
				t.Fatal("call state survived close")
			}
		})
	}
}

func TestCancelNotificationDoesNotBlockOtherPrompts(t *testing.T) {
	wire := newPermissionBindingWire(t, false)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	first, second := wire.children[0], wire.children[1]
	prompts := make(chan *RPCMessage, 1)
	cancels := make(chan string, 4)
	first.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		prompts <- msg
		return nil, nil
	})
	// Stop the reader on child A so that writing its cancel would block.
	release := make(chan struct{})
	unpause, stop := context.WithCancel(ctx)
	defer stop()
	first.SetNotificationHandler(func(msg *RPCMessage) {
		switch msg.Method {
		case "test/pause":
			close(release)
			<-unpause.Done()
		case "session/cancel":
			cancels <- "A"
		case "test/barrier":
			cancels <- "barrier"
		}
	})
	second.SetNotificationHandler(func(msg *RPCMessage) { cancels <- "B" })
	second.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		return NewResultResponse(msg.ID, map[string]string{"stopReason": "end_turn"}), nil
	})
	prompt := func(id string) <-chan *RPCMessage {
		done := make(chan *RPCMessage, 1)
		go func() {
			result, _ := wire.client.Call(ctx, "session/prompt", map[string]string{"sessionId": id})
			done <- result
		}()
		return done
	}
	resultA := prompt("binding-session-0")
	req := awaitTransport(t, prompts)
	child := wire.runner.getSession("binding-session-0").downstream
	if err := child.Notify("test/pause", nil); err != nil {
		t.Fatal(err)
	}
	awaitTransport(t, release)
	if err := wire.client.Notify("session/cancel", map[string]string{"sessionId": "binding-session-0"}); err != nil {
		t.Fatal(err)
	}
	if resp := awaitTransport(t, prompt("binding-session-1")); resp == nil || resp.Error != nil {
		t.Fatalf("independent prompt failed: %+v", resp)
	}
	stop()
	if got := awaitTransport(t, cancels); got != "A" {
		t.Fatalf("cancel misdirected to %s", got)
	}
	if err := first.SendResponse(NewResultResponse(req.ID, map[string]string{"stopReason": "cancelled"})); err != nil {
		t.Fatal(err)
	}
	if resp := awaitTransport(t, resultA); resp == nil || resp.Error != nil {
		t.Fatalf("cancelled prompt failed: %+v", resp)
	}
	if err := child.Notify("test/barrier", nil); err != nil {
		t.Fatal(err)
	}
	if got := awaitTransport(t, cancels); got != "barrier" {
		t.Fatalf("duplicate cancel sent to %s", got)
	}
}

func TestPendingPromptHoldsWorkerUntilSettlement(t *testing.T) {
	wire := newPermissionBindingWire(t, false)
	wire.runner.upstream.SetMaxConcurrentRequests(1)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	prompts := make(chan *RPCMessage, 1)
	wire.children[0].SetHandler(func(msg *RPCMessage) (*RPCResponse, error) { prompts <- msg; return nil, nil })
	done := make(chan error, 1)
	go func() {
		_, err := wire.client.Call(ctx, "session/prompt", map[string]string{"sessionId": "binding-session-0"})
		done <- err
	}()
	req := awaitTransport(t, prompts)
	resp, err := wire.client.Call(ctx, "session/prompt", map[string]string{"sessionId": "binding-session-1"})
	if err != nil || resp.Error == nil || resp.Error.Code != ErrOverloaded {
		t.Errorf("pending prompt escaped worker limit: %+v %v", resp, err)
	}
	if err := wire.children[0].SendResponse(NewResultResponse(req.ID, map[string]string{"stopReason": "end_turn"})); err != nil {
		t.Fatal(err)
	}
	if err := awaitTransport(t, done); err != nil {
		t.Fatal(err)
	}
}

func TestRunnerDisconnectInterruptsPendingSessionBootstrap(t *testing.T) {
	cfg := config.Default()
	cfg.Agent.Command = "controlled-binding-agent"
	runner := NewRunner(cfg)
	client, input := net.Pipe()
	child, agent := net.Pipe()
	for _, conn := range []net.Conn{client, input, child, agent} {
		defer conn.Close()
	}
	downstream := NewConn(child, child)
	runner.SetSpawnFunc(func(config.AgentConfig) (*Conn, *exec.Cmd, error) { return downstream, nil, nil })
	run := make(chan error, 1)
	go func() { run <- runner.Run(input, input) }()
	if err := client.SetDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	if err := agent.SetDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	request, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "method": "session/new", "id": 1, "params": map[string]string{"cwd": t.TempDir()}})
	if err != nil {
		t.Fatal(err)
	}
	if err := WriteLineMessage(client, request); err != nil {
		t.Fatal(err)
	}
	reader := bufio.NewReader(agent)
	if _, err := ReadLineMessage(reader); err != nil {
		t.Fatal(err)
	}
	// The child hasn't answered initialize, so there's no published session yet.
	client.Close()
	if err := awaitTransport(t, run); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadLineMessage(reader); !errors.Is(err, io.EOF) {
		t.Fatalf("child still waiting after runner disconnect: %v", err)
	}
}

func TestCancellationConcurrentWithTransportEOF(t *testing.T) {
	for range 20 {
		local, peer := net.Pipe()
		conn := NewConn(local, local)
		run := make(chan error, 1)
		call := make(chan error, 1)
		ctx, cancel := context.WithCancel(context.Background())
		go func() { run <- conn.Run() }()
		go func() { _, err := conn.Call(ctx, "held", nil); call <- err }()
		if _, err := ReadLineMessage(bufio.NewReader(peer)); err != nil {
			cancel()
			t.Fatal(err)
		}
		go cancel()
		peer.Close()
		if err := awaitTransport(t, call); !errors.Is(err, context.Canceled) && !errors.Is(err, ErrConnectionClosed) {
			t.Fatalf("unexpected call outcome: %v", err)
		}
		if err := awaitTransport(t, run); err != nil {
			t.Fatal(err)
		}
	}
}

func TestProtocolErrorKeepsReaderAvailable(t *testing.T) {
	client, server, cleanup := makeD5TestPair(t)
	defer cleanup()
	server.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		if msg.Method == "unsupported" {
			return NewErrorResponse(msg.ID, ErrMethodNotFound, "unsupported"), nil
		}
		return NewResultResponse(msg.ID, true), nil
	})
	go client.Run()
	go server.Run()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	response, err := client.Call(ctx, "unsupported", nil)
	if err != nil || response.Error == nil || response.Error.Code != ErrMethodNotFound {
		t.Fatalf("unexpected protocol error: %+v %v", response, err)
	}
	response, err = client.Call(ctx, "ping", nil)
	if err != nil || response.Error != nil || string(response.Result) != "true" {
		t.Fatalf("reader lost after a protocol error: %+v %v", response, err)
	}
}

type valuePipe struct {
	net.Conn
	scratch []byte
}

func TestShutdownAcceptsValueTransport(t *testing.T) {
	a, b := net.Pipe()
	defer a.Close()
	b.Close()
	pipe := valuePipe{Conn: a}
	if err := NewConn(pipe, pipe).Run(); err != nil {
		t.Fatalf("unexpected shutdown error: %v", err)
	}
}

func TestRejectedLocalMessageLeavesTransportUsable(t *testing.T) {
	var out strings.Builder
	conn := NewConn(strings.NewReader(""), &out)
	if err := conn.Notify("oversized", strings.Repeat("x", MaxMessageSize)); err == nil {
		t.Fatal("oversized message accepted")
	}
	if out.Len() != 0 {
		t.Fatal("rejected message reached the transport")
	}
	if err := conn.Notify("still-open", nil); err != nil || out.Len() == 0 || conn.lifetime.Err() != nil {
		t.Fatalf("valid notification failed after local rejection: %v", err)
	}
}
