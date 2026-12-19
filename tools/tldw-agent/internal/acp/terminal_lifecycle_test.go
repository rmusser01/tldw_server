//go:build unix

package acp

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/workspace"
)

const idleTerminal = "exec sleep 30"

func terminalConfig(t *testing.T, command string) *config.Config {
	t.Helper()
	cfg := config.Default()
	cfg.Workspace.DefaultRoot = t.TempDir()
	cfg.Execution.Enabled = true
	cfg.Execution.CustomCommands = []config.CustomCommand{{ID: "fixture", Template: command}}
	return cfg
}

func startTerminal(t *testing.T, m *TerminalManager, command string) *terminalProcess {
	t.Helper()
	parts := strings.Fields(command)
	id, err := m.Create(parts[0], parts[1:], "", 0)
	if err != nil {
		t.Fatal(err)
	}
	proc := m.get(id)
	t.Cleanup(func() {
		proc.cancel()
		select {
		case <-proc.done:
		case <-time.After(3 * time.Second):
			t.Error("fixture process did not stop")
		}
	})
	return proc
}

func requireTerminalReaped(t *testing.T, m *TerminalManager, proc *terminalProcess) {
	t.Helper()
	if m.get(proc.id) != nil {
		t.Error("retained terminal after cleanup")
	}
	select {
	case <-proc.done:
		if proc.cmd.ProcessState == nil {
			t.Error("child was not reaped")
		}
	default:
		t.Error("cleanup returned before terminal completion")
	}
}

func TestSessionEndReapsTerminals(t *testing.T) {
	for _, path := range []string{"close", "downstream_failure", "shutdown", "concurrent"} {
		t.Run(path, func(t *testing.T) {
			cfg := terminalConfig(t, idleTerminal)
			cfg.Agent.Command = "stub-agent"
			r := NewRunner(cfg)
			r.upstream = NewConn(strings.NewReader(""), io.Discard)
			client, peer := net.Pipe()
			t.Cleanup(func() { client.Close(); peer.Close() })
			adapter := NewConn(peer, peer)
			newStubAgent(adapter, "owned", nil)
			go adapter.Run()
			r.SetSpawnFunc(func(config.AgentConfig) (*Conn, *exec.Cmd, error) {
				return NewConn(client, client), nil, nil
			})
			params, _ := json.Marshal(map[string]string{"cwd": cfg.Workspace.DefaultRoot})
			resp, err := r.handleSessionNew(&RPCMessage{Params: params})
			if err != nil || resp.Error != nil {
				t.Fatalf("new session: %+v, %v", resp, err)
			}
			session := r.getSession("owned")
			m := session.terminal
			a := startTerminal(t, m, idleTerminal)
			b := startTerminal(t, m, idleTerminal)
			switch path {
			case "close":
				resp, err := r.handleSessionClose(&RPCMessage{Params: json.RawMessage(`{"sessionId":"owned"}`)})
				if err != nil || resp.Error != nil {
					t.Fatalf("close: %+v, %v", resp, err)
				}
			case "downstream_failure":
				peer.Close()
				deadline := time.Now().Add(3 * time.Second)
				for r.getSession("owned") != nil && time.Now().Before(deadline) {
					time.Sleep(time.Millisecond)
				}
			case "shutdown":
				r.shutdown()
			case "concurrent":
				var wg sync.WaitGroup
				for _, f := range []func(){
					r.shutdown,
					r.shutdown,
					func() { peer.Close() },
					func() { _ = m.Release(a.id) },
					func() { _ = m.Kill(b.id) },
				} {
					wg.Add(1)
					go func() { defer wg.Done(); f() }()
				}
				wg.Wait()
			}
			if r.getSession("owned") != nil {
				t.Fatal("session still registered")
			}
			requireTerminalReaped(t, m, a)
			requireTerminalReaped(t, m, b)
			if id, err := m.Create("exec", []string{"sleep", "30"}, "", 0); err == nil {
				_ = m.Release(id)
				t.Error("terminal started after session ended")
			}
		})
	}
}

func TestTerminalReleaseWaitsAndIsIdempotent(t *testing.T) {
	cfg := terminalConfig(t, idleTerminal)
	m := NewTerminalManager(cfg, workspace.NewSession(cfg))
	proc := startTerminal(t, m, idleTerminal)
	for i := 0; i < 2; i++ {
		if err := m.Release(proc.id); err != nil {
			t.Fatal(err)
		}
		requireTerminalReaped(t, m, proc)
	}
}

func TestTerminalExitIncludesBothOutputStreams(t *testing.T) {
	// The shell exits first. Both descriptors still have pending writers.
	const command = "(sleep 0.1; printf stdout; printf stderr >&2) & exit 7"
	cfg := terminalConfig(t, command)
	m := NewTerminalManager(cfg, workspace.NewSession(cfg))
	proc := startTerminal(t, m, command)
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	status, err := m.WaitForExitContext(ctx, proc.id)
	if err != nil || status.ExitCode == nil || *status.ExitCode != 7 {
		t.Fatalf("wait: %+v, %v", status, err)
	}
	for i := 0; i < 2; i++ {
		output, truncated, exit, err := m.Output(proc.id)
		if err != nil || truncated || exit == nil || exit.ExitCode == nil || *exit.ExitCode != 7 || output != "stdoutstderr" {
			t.Fatalf("final output: %q truncated=%v exit=%+v err=%v", output, truncated, exit, err)
		}
	}
	if err := m.Release(proc.id); err != nil {
		t.Fatal(err)
	}
}

func TestTerminalReleaseStopsShellChildren(t *testing.T) {
	// The foreground shell is waiting for a child holding the same output pipe.
	const command = "(printf ready; sleep 0.5; touch survived) & wait"
	cfg := terminalConfig(t, command)
	m := NewTerminalManager(cfg, workspace.NewSession(cfg))
	proc := startTerminal(t, m, command)
	deadline := time.Now().Add(3 * time.Second)
	for {
		output, _, _, err := m.Output(proc.id)
		if err != nil || time.Now().After(deadline) {
			t.Fatalf("waiting for shell child: %q, %v", output, err)
		}
		if output == "ready" {
			break
		}
		time.Sleep(time.Millisecond)
	}
	if err := m.Release(proc.id); err != nil {
		t.Fatal(err)
	}
	// Release joins the pipe. A surviving child would touch the file before EOF.
	requireTerminalReaped(t, m, proc)
	if _, err := os.Stat(filepath.Join(cfg.Workspace.DefaultRoot, "survived")); !os.IsNotExist(err) {
		t.Fatalf("shell child outlived release: %v", err)
	}
}

func TestTerminalCannotStartBeforeSessionRegistration(t *testing.T) {
	cfg := terminalConfig(t, idleTerminal)
	cfg.Security.RequireApprovalForExec = false
	r := NewRunner(cfg)
	m := NewTerminalManager(cfg, workspace.NewSession(cfg))
	t.Cleanup(m.Close)
	resp, err := r.handleDownstreamRequest(&Session{terminal: m}, &RPCMessage{
		Method: "terminal/create",
		Params: json.RawMessage(`{"command":"exec","args":["sleep","30"]}`),
	})
	if err != nil || resp.Error == nil {
		t.Fatalf("terminal without a registered owner: %+v, %v", resp, err)
	}
}

func TestSessionNewCannotPublishAfterShutdown(t *testing.T) {
	cfg := terminalConfig(t, idleTerminal)
	cfg.Agent.Command = "stub-agent"
	r := NewRunner(cfg)
	r.upstream = NewConn(strings.NewReader(""), io.Discard)
	client, peer := net.Pipe()
	t.Cleanup(func() { client.Close(); peer.Close() })
	adapter := NewConn(peer, peer)
	adapter.SetHandler(func(msg *RPCMessage) (*RPCResponse, error) {
		if msg.Method == "session/new" {
			r.shutdown()
			return NewResultResponse(msg.ID, map[string]string{"sessionId": "late"}), nil
		}
		return NewResultResponse(msg.ID, nil), nil
	})
	go adapter.Run()
	r.SetSpawnFunc(func(config.AgentConfig) (*Conn, *exec.Cmd, error) { return NewConn(client, client), nil, nil })
	params, _ := json.Marshal(map[string]string{"cwd": cfg.Workspace.DefaultRoot})
	resp, err := r.handleSessionNew(&RPCMessage{Params: params})
	if err != nil || resp.Error == nil || r.getSession("late") != nil {
		t.Fatalf("late session after shutdown: %+v, %v", resp, err)
	}
}
