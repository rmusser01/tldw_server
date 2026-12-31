package acp

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os/exec"
	"testing"
	"time"

	"github.com/tldw/tldw-agent/internal/config"
)

func makeD5TestPair(t *testing.T) (*Conn, *Conn, func()) {
	t.Helper()
	aToBR, aToBW := io.Pipe()
	bToAR, bToAW := io.Pipe()
	a := NewConn(bToAR, aToBW)
	b := NewConn(aToBR, bToAW)
	cleanup := func() {
		_ = aToBW.Close()
		_ = bToAW.Close()
		_ = aToBR.Close()
		_ = bToAR.Close()
	}
	return a, b, cleanup
}

func TestConnOverloadRejectsWithoutBlockingResponsesOrCancel(t *testing.T) {
	client, server, cleanup := makeD5TestPair(t)
	defer cleanup()

	server.SetMaxConcurrentRequests(1)

	blockCh := make(chan struct{})
	cancelSeen := make(chan struct{}, 1)

	server.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		if msg.Method == "slow/op" {
			<-blockCh
			return NewResultResponse(msg.ID, map[string]bool{"ok": true}), nil
		}
		if msg.Method == "session/cancel" {
			return NewResultResponse(msg.ID, map[string]bool{"cancelled": true}), nil
		}
		return NewResultResponse(msg.ID, map[string]bool{"ok": true}), nil
	})
	server.SetNotificationHandler(func(msg *RPCMessage) {
		if msg.Method == "session/cancel" {
			select {
			case cancelSeen <- struct{}{}:
			default:
			}
		}
	})

	go func() { _ = client.Run() }()
	go func() { _ = server.Run() }()

	slowDone := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_, err := client.Call(ctx, "slow/op", nil)
		slowDone <- err
	}()

	// Wait briefly so slow/op occupies the single worker slot.
	time.Sleep(40 * time.Millisecond)

	// Second request must be explicitly rejected with ErrOverloaded without blocking.
	ctx2, cancel2 := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel2()
	resp, err := client.Call(ctx2, "other/op", nil)
	if err != nil {
		t.Fatalf("expected JSON-RPC overload response, got transport error: %v", err)
	}
	if resp.Error == nil || resp.Error.Code != ErrOverloaded {
		t.Fatalf("expected ErrOverloaded (%d), got %+v", ErrOverloaded, resp.Error)
	}

	// Cancel notification must still flow immediately on the reserved fast path.
	if err := client.Notify("session/cancel", map[string]string{"sessionId": "s1"}); err != nil {
		t.Fatalf("notify failed: %v", err)
	}
	select {
	case <-cancelSeen:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("session/cancel notification blocked while worker slots were full")
	}

	close(blockCh)
	if err := <-slowDone; err != nil {
		t.Fatalf("slow/op failed: %v", err)
	}
}

func TestConnUnmarshalErrorMarksClosedAndWakesPendingCallers(t *testing.T) {
	pr, pw := io.Pipe()
	var out bytes.Buffer
	conn := NewConn(pr, &out)

	runDone := make(chan error, 1)
	go func() {
		runDone <- conn.Run()
	}()

	callDone := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
		defer cancel()
		_, err := conn.Call(ctx, "ping", nil)
		callDone <- err
	}()

	time.Sleep(25 * time.Millisecond)
	_, _ = pw.Write([]byte("{not-valid-json}\n"))

	select {
	case err := <-callDone:
		if err == nil {
			t.Fatal("expected error when connection failed on malformed JSON")
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("pending caller hung after Conn.Run unmarshal error")
	}
	_ = <-runDone
}

func TestRunnerSessionCancelGenerationFenceAndConcurrentDownstreamPermission(t *testing.T) {
	cfg := config.Default()
	cfg.Security.RequireApprovalForWrites = false
	cfg.Execution.Enabled = true
	cfg.Agents.Default = "stub"
	cfg.Agents.Agents = []config.RegisteredAgent{
		{Type: "stub", Name: "Stub", Command: "stub-agent"},
	}
	runner := NewRunner(cfg)

	upstreamClient, upstreamServer, cleanupUp := makeD5TestPair(t)
	defer cleanupUp()
	runner.upstream = upstreamServer
	upstreamServer.SetHandler(runner.handleUpstreamRequest)
	upstreamServer.SetNotificationHandler(runner.handleUpstreamNotification)

	// Session A downstream: requests permission and waits; records cancels.
	downAClient, downAServer, cleanupA := makeD5TestPair(t)
	defer cleanupA()
	downACancels := make(chan string, 4)
	downAPermRelease := make(chan struct{})
	downAUpdates := make(chan string, 4)

	// Session B downstream: completes immediately.
	downBClient, downBServer, cleanupB := makeD5TestPair(t)
	defer cleanupB()

	spawnIdx := 0
	runner.SetSpawnFunc(func(_ config.AgentConfig) (*Conn, *exec.Cmd, error) {
		spawnIdx++
		if spawnIdx == 1 {
			return downAClient, nil, nil
		}
		return downBClient, nil, nil
	})

	// Configure downstream A peer
	downAServer.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		switch msg.Method {
		case "initialize":
			return NewResultResponse(msg.ID, map[string]interface{}{"protocolVersion": 1}), nil
		case "session/new":
			return NewResultResponse(msg.ID, map[string]string{"sessionId": "sess-A"}), nil
		case "session/prompt":
			var p sessionPromptParams
			_ = json.Unmarshal(msg.Params, &p)
			// Fire permission request upstream while also sending an update concurrently!
			go func() {
				<-downAPermRelease
				_ = downAServer.Notify("session/update", map[string]interface{}{
					"sessionId": "sess-A",
					"update":    map[string]interface{}{"sessionUpdate": "agent_message_chunk", "content": map[string]string{"type": "text", "text": "post-perm"}},
				})
			}()
			_, _ = downAServer.Call(context.Background(), "session/request_permission", map[string]interface{}{
				"sessionId": "sess-A",
				"tool":      map[string]interface{}{"name": "bash", "input": map[string]string{"cmd": "ls"}},
			})
			return NewResultResponse(msg.ID, map[string]string{"stopReason": "end_turn"}), nil
		default:
			return NewResultResponse(msg.ID, nil), nil
		}
	})
	downAServer.SetNotificationHandler(func(msg *RPCMessage) {
		if msg.Method == "session/cancel" {
			downACancels <- string(msg.Params)
		}
	})

	// Configure downstream B peer
	downBServer.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		switch msg.Method {
		case "initialize":
			return NewResultResponse(msg.ID, map[string]interface{}{"protocolVersion": 1}), nil
		case "session/new":
			return NewResultResponse(msg.ID, map[string]string{"sessionId": "sess-B"}), nil
		case "session/prompt":
			return NewResultResponse(msg.ID, map[string]string{"stopReason": "end_turn", "session": "B"}), nil
		default:
			return NewResultResponse(msg.ID, nil), nil
		}
	})

	permReceived := make(chan struct{}, 2)
	permGate := make(chan struct{})
	upstreamClient.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		if msg.Method == "session/request_permission" {
			permReceived <- struct{}{}
			<-permGate
			return NewResultResponse(msg.ID, map[string]interface{}{
				"outcome": map[string]string{"outcome": "approved"},
			}), nil
		}
		return NewResultResponse(msg.ID, nil), nil
	})
	upstreamClient.SetNotificationHandler(func(msg *RPCMessage) {
		if msg.Method == "session/update" {
			downAUpdates <- string(msg.Params)
		}
	})

	go func() { _ = upstreamClient.Run() }()
	go func() { _ = upstreamServer.Run() }()
	go func() { _ = downAServer.Run() }()
	go func() { _ = downBServer.Run() }()

	tmpDir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if resp, err := upstreamClient.Call(ctx, "session/new", map[string]string{"cwd": tmpDir}); err != nil || resp.Error != nil {
		t.Fatalf("session/new A failed: resp=%+v err=%v", resp, err)
	}
	if resp, err := upstreamClient.Call(ctx, "session/new", map[string]string{"cwd": tmpDir}); err != nil || resp.Error != nil {
		t.Fatalf("session/new B failed: resp=%+v err=%v", resp, err)
	}

	// Start prompt A (generation 1) which blocks on permission.
	promptADone := make(chan error, 1)
	go func() {
		_, err := upstreamClient.Call(ctx, "session/prompt", map[string]interface{}{
			"sessionId":  "sess-A",
			"attemptId":  "att-A-1",
			"generation": 1,
		})
		promptADone <- err
	}()

	select {
	case <-permReceived:
	case <-time.After(1 * time.Second):
		t.Fatal("did not receive permission request for session A")
	}

	// While A awaits permission, B must complete cleanly through the shared upstream reader!
	respB, err := upstreamClient.Call(ctx, "session/prompt", map[string]interface{}{
		"sessionId":  "sess-B",
		"attemptId":  "att-B-1",
		"generation": 1,
	})
	if err != nil || respB == nil || respB.Error != nil {
		t.Fatalf("session B prompt failed while A awaited permission: resp=%+v err=%v", respB, err)
	}

	// While A's downstream permission call is STILL waiting, downstream A's update must STILL flow
	// (proves downstream.Run() is NOT blocked by handlePermissionRequest!).
	close(downAPermRelease)
	select {
	case <-downAUpdates:
	case <-time.After(1 * time.Second):
		t.Fatal("downstream A session/update was blocked while permission waited")
	}

	// Release A gen 1 and start A gen 2.
	close(permGate)
	if err := <-promptADone; err != nil {
		t.Fatalf("prompt A gen 1 failed: %v", err)
	}

	// Start A gen 2, then send a STALE cancel for gen 1 -> MUST NOT forward cancel downstream!
	permGate2 := make(chan struct{})
	upstreamClient.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		if msg.Method == "session/request_permission" {
			permReceived <- struct{}{}
			<-permGate2
			return NewResultResponse(msg.ID, map[string]interface{}{
				"outcome": map[string]string{"outcome": "approved"},
			}), nil
		}
		return NewResultResponse(msg.ID, nil), nil
	})
	promptA2Done := make(chan error, 1)
	go func() {
		_, err := upstreamClient.Call(ctx, "session/prompt", map[string]interface{}{
			"sessionId":  "sess-A",
			"attemptId":  "att-A-2",
			"generation": 2,
		})
		promptA2Done <- err
	}()
	select {
	case <-permReceived:
	case <-time.After(1 * time.Second):
		t.Fatal("did not receive permission request for session A gen 2")
	}

	// Stale cancel for gen 1 MUST NOT reach downstream A!
	_ = upstreamClient.Notify("session/cancel", map[string]interface{}{
		"sessionId":  "sess-A",
		"attemptId":  "att-A-1",
		"generation": 1,
	})
	select {
	case got := <-downACancels:
		t.Fatalf("stale generation 1 cancel leaked to active generation 2: %s", got)
	case <-time.After(150 * time.Millisecond):
	}

	// Matching cancel for gen 2 MUST reach downstream A immediately!
	_ = upstreamClient.Notify("session/cancel", map[string]interface{}{
		"sessionId":  "sess-A",
		"attemptId":  "att-A-2",
		"generation": 2,
	})
	select {
	case <-downACancels:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("matching generation 2 cancel did not reach downstream A")
	}
	close(permGate2)
	_ = <-promptA2Done
}

func TestTerminalWaitForExitContextUnblocksOnCancel(t *testing.T) {
	mgr := &TerminalManager{
		terminals: map[string]*terminalProcess{
			"term_1": {
				id:   "term_1",
				done: make(chan struct{}),
			},
		},
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, err := mgr.WaitForExitContext(ctx, "term_1")
		done <- err
	}()
	time.Sleep(20 * time.Millisecond)
	cancel()
	select {
	case err := <-done:
		if err != context.Canceled {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("WaitForExitContext did not unblock on context cancel")
	}
}

func TestRunnerSessionNewReturnsErrorWhenUpstreamNil(t *testing.T) {
	cfg := config.Default()
	cfg.Agents.Default = "stub"
	cfg.Agents.Agents = []config.RegisteredAgent{
		{Type: "stub", Name: "Stub", Command: "stub-agent"},
	}
	runner := NewRunner(cfg)
	rawID := json.RawMessage(`1`)
	params, err := json.Marshal(map[string]string{"cwd": t.TempDir()})
	if err != nil {
		t.Fatalf("marshal params: %v", err)
	}
	resp, err := runner.handleSessionNew(&RPCMessage{
		ID:     rawID,
		Method: "session/new",
		Params: params,
	})
	if err != nil {
		t.Fatalf("unexpected handler error: %v", err)
	}
	if resp == nil || resp.Error == nil || resp.Error.Code != ErrInternal {
		t.Fatalf("expected ErrInternal response when upstream is nil, got %+v", resp)
	}
}

func TestSessionStopPromptTombstoneConsumedByPrompt(t *testing.T) {
	cfg := config.Default()
	runner := NewRunner(cfg)
	_, upstreamServer, cleanupUp := makeD5TestPair(t)
	defer cleanupUp()
	runner.upstream = upstreamServer

	downClient, downServer, cleanupDown := makeD5TestPair(t)
	defer cleanupDown()

	downCancels := make(chan string, 4)
	promptGate := make(chan struct{})
	downServer.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		if msg.Method == "session/prompt" {
			select {
			case <-promptGate:
			case <-time.After(300 * time.Millisecond):
			}
			return NewResultResponse(msg.ID, map[string]string{"stopReason": "end_turn"}), nil
		}
		return NewResultResponse(msg.ID, nil), nil
	})
	downServer.SetNotificationHandler(func(msg *RPCMessage) {
		if msg.Method == "session/cancel" {
			downCancels <- string(msg.Params)
			select {
			case <-promptGate:
			default:
				close(promptGate)
			}
		}
	})
	go func() { _ = downClient.Run() }()
	go func() { _ = downServer.Run() }()

	sess := &Session{id: "sess-tombstone", downstream: downClient}
	runner.sessions[sess.id] = sess

	// 1) Unscoped cancel while idle MUST NOT poison the next prompt.
	sess.stopPrompt(sessionPromptParams{SessionID: sess.id}, json.RawMessage(`{"sessionId":"sess-tombstone"}`))
	if sess.pendingCancel != nil {
		t.Fatal("unscoped cancel while idle should not be stored in pendingCancel")
	}

	// 2) Scoped cancel arriving before prompt registers MUST be forwarded downstream.
	rawCancel := json.RawMessage(`{"sessionId":"sess-tombstone","attemptId":"att-1","generation":1}`)
	sess.stopPrompt(sessionPromptParams{
		SessionID:  sess.id,
		AttemptID:  "att-1",
		Generation: 1,
	}, rawCancel)

	rawID := json.RawMessage(`2`)
	resp, err := runner.handleSessionPrompt(&RPCMessage{
		ID:     rawID,
		Method: "session/prompt",
		Params: rawCancel,
	})
	if err != nil || resp == nil || resp.Error != nil {
		t.Fatalf("handleSessionPrompt failed: resp=%+v err=%v", resp, err)
	}
	select {
	case got := <-downCancels:
		if got != string(rawCancel) {
			t.Fatalf("unexpected downstream cancel payload: %s", got)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("expected scoped pendingCancel to be forwarded downstream on prompt registration")
	}
}

// A peer can read the complete reply before the transport's Write returns.
type promptReplyWriter struct {
	replies chan []byte
	release chan struct{}
}

func (w *promptReplyWriter) Write(data []byte) (int, error) {
	w.replies <- bytes.Clone(data)
	<-w.release
	return len(data), nil
}

func TestRunnerPromptSuccessorAfterReply(t *testing.T) {
	downstream, peer, cleanup := makeD5TestPair(t)
	defer cleanup()
	prompt2Seen := make(chan struct{}, 1)
	peerCalls := 0
	peer.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		peerCalls++
		if peerCalls == 2 {
			select {
			case prompt2Seen <- struct{}{}:
			default:
			}
		}
		return NewResultResponse(msg.ID, map[string]string{"stopReason": "end_turn"}), nil
	})
	go func() { _ = downstream.Run() }()
	go func() { _ = peer.Run() }()

	inR, inW := io.Pipe()
	out := &promptReplyWriter{replies: make(chan []byte, 2), release: make(chan struct{}, 2)}
	defer close(out.release)

	runner := NewRunner(&config.Config{})
	runner.upstream = NewConn(inR, out)
	runner.upstream.SetHandler(runner.handleUpstreamRequest)
	runner.sessions["s"] = &Session{id: "s", downstream: downstream}

	runDone := make(chan error, 1)
	go func() { runDone <- runner.upstream.Run() }()

	sendPrompt := func(id string) {
		t.Helper()
		payload := []byte(`{"jsonrpc":"2.0","id":` + id + `,"method":"session/prompt","params":{"sessionId":"s"}}`)
		if err := WriteLineMessage(inW, payload); err != nil {
			t.Fatalf("write prompt %s: %v", id, err)
		}
	}

	sendPrompt("1")
	select {
	case data := <-out.replies:
		var reply RPCMessage
		if err := json.Unmarshal(data, &reply); err != nil || string(reply.ID) != "1" || reply.Error != nil {
			t.Fatalf("prompt 1 returned %s, %v", data, err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("prompt 1 did not reply")
	}

	// Worker 1 is still blocked inside out.Write; send prompt 2 and prove it is
	// read, dispatched, and admitted downstream before write 1 completes.
	sendPrompt("2")
	select {
	case <-prompt2Seen:
	case <-time.After(2 * time.Second):
		t.Fatal("prompt 2 was not admitted downstream while prompt 1 reply write was blocked")
	}

	out.release <- struct{}{}
	select {
	case data := <-out.replies:
		var reply RPCMessage
		if err := json.Unmarshal(data, &reply); err != nil || string(reply.ID) != "2" || reply.Error != nil {
			t.Fatalf("prompt 2 returned %s, %v", data, err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("prompt 2 did not reply")
	}

	out.release <- struct{}{}
	_ = inW.Close()
	select {
	case err := <-runDone:
		if err != nil {
			t.Fatalf("upstream Run returned error: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("upstream Run did not exit after pipe close")
	}
}
