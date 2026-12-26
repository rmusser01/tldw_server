package acp

import (
	"bufio"
	"context"
	"errors"
	"math"
	"net"
	"testing"
	"time"
)

func TestConnCallRawReturnsConnectionClosedErrorOnEOF(t *testing.T) {
	clientConn, serverConn := net.Pipe()
	conn := NewConn(clientConn, clientConn)

	runErr := make(chan error, 1)
	go func() {
		runErr <- conn.Run()
	}()

	t.Cleanup(func() {
		_ = clientConn.Close()
		_ = serverConn.Close()
		select {
		case <-runErr:
		case <-time.After(time.Second):
		}
	})

	serverRead := make(chan struct{}, 1)
	go func() {
		reader := bufio.NewReader(serverConn)
		_, _ = ReadLineMessage(reader)
		serverRead <- struct{}{}
		_ = serverConn.Close()
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel()

	_, err := conn.CallRaw(ctx, "session/new", nil)
	if err == nil {
		t.Fatalf("expected call to fail when peer closes connection")
	}
	if errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("call should fail due closed connection, got timeout: %v", err)
	}

	select {
	case <-serverRead:
	case <-time.After(time.Second):
		t.Fatalf("test did not observe request write before close")
	}
}

func TestConnLocalResponseErrorFallsBackWithoutClosingConn(t *testing.T) {
	clientConn, serverConn := net.Pipe()
	client := NewConn(clientConn, clientConn)
	server := NewConn(serverConn, serverConn)

	server.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		if msg.Method == "bad/result" {
			return NewResultResponse(msg.ID, math.NaN()), nil
		}
		return NewResultResponse(msg.ID, map[string]bool{"ok": true}), nil
	})

	go func() { _ = client.Run() }()
	go func() { _ = server.Run() }()
	t.Cleanup(func() {
		_ = clientConn.Close()
		_ = serverConn.Close()
	})

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	resp, err := client.Call(ctx, "bad/result", nil)
	if err != nil {
		t.Fatalf("expected fallback JSON-RPC error response, got transport error: %v", err)
	}
	if resp.Error == nil || resp.Error.Code != ErrInternal {
		t.Fatalf("expected ErrInternal fallback response, got %+v", resp)
	}

	okResp, err := client.Call(ctx, "ping", nil)
	if err != nil {
		t.Fatalf("connection should remain open after local response marshal failure: %v", err)
	}
	if okResp.Error != nil {
		t.Fatalf("unexpected RPC error on follow-up call: %+v", okResp.Error)
	}
}
