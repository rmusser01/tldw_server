package acp

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/tldw/tldw-agent/internal/config"
)

func promptOnlyRunnerConfig(t *testing.T) *config.Config {
	t.Helper()
	path := filepath.Join(t.TempDir(), "runner.yaml")
	if err := os.WriteFile(path, []byte("acp_prompt_only: true\nagent: {command: stub-agent}\n"), 0600); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.LoadFromRequired(path)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestRunnerPromptOnlyRejectsMCPBeforeSpawn(t *testing.T) {
	runner := NewRunner(promptOnlyRunnerConfig(t))
	for _, tc := range []struct{ name, extra string }{
		{"stdio", `"mcpServers":[{"type":"stdio","command":"stub"}]`},
		{"http", `"mcpServers":[{"type":"http","url":"https://example.invalid/mcp"}]`},
		{"sse", `"mcpServers":[{"type":"sse"}]`},
		{"websocket", `"mcpServers":[{"type":"websocket"}]`},
		{"unknown transport", `"mcpServers":[{"type":"extension"}]`},
		{"null", `"mcpServers":null`},
		{"malformed", `"mcpServers":{}`},
		{"case alias", `"McpServers":[{}]`},
		{"duplicate", `"mcpServers":[{}],"mcpServers":[]`},
		{"environment override", `"env":{"OPENCODE_CONFIG":"untrusted.json"}`},
		{"extension", `"_meta":{"mcpServers":[{}]}`},
		{"mode override", `"promptOnly":false,"mcpServers":[{}]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spawned := false
			runner.SetSpawnFunc(func(config.AgentConfig) (*Conn, *exec.Cmd, error) {
				spawned = true
				return nil, nil, os.ErrPermission
			})
			cwd, _ := json.Marshal(t.TempDir())
			msg := &RPCMessage{ID: json.RawMessage("41"), Method: "session/new", Params: json.RawMessage(`{"cwd":` + string(cwd) + "," + tc.extra + "}")}
			resp, err := runner.handleUpstreamRequest(msg)
			if spawned || err != nil || resp == nil || resp.Error == nil || resp.Error.Code != ErrInvalidParams || string(resp.ID) != "41" {
				t.Fatalf("spawned=%v, response=%+v, error=%v", spawned, resp, err)
			}
		})
	}
}

func TestRunnerPromptOnlyDeniesDownstreamBeforeHandlers(t *testing.T) {
	runner := NewRunner(promptOnlyRunnerConfig(t))
	for _, method := range []string{
		"fs/read_text_file", "fs/write_text_file", "search/grep", "search/glob",
		"git/status", "git/diff", "git/log", "git/branch",
		"terminal/create", "terminal/output", "terminal/wait_for_exit", "terminal/kill", "terminal/release",
		"workspace/request_access", "extension/tool",
	} {
		t.Run(method, func(t *testing.T) {
			// No session or parseable parameters: denial must precede both.
			msg := &RPCMessage{ID: json.RawMessage("41"), Method: method, Params: json.RawMessage(`{`)}
			resp, err := runner.handleDownstreamRequest(nil, msg)
			if err != nil || resp == nil || resp.Error == nil || resp.Error.Code != ErrInvalidReq || string(resp.ID) != "41" {
				t.Fatalf("response=%+v, error=%v", resp, err)
			}
		})
	}
}

func TestRunnerPromptOnlyDoesNotRelayEffectNotifications(t *testing.T) {
	runner := NewRunner(promptOnlyRunnerConfig(t))
	var sent bytes.Buffer
	runner.upstream = NewConn(&bytes.Buffer{}, &sent)
	for _, method := range []string{"session/request_permission", "workspace/request_access", "terminal/create", "mcp/connect"} {
		runner.handleDownstreamNotification(nil, &RPCMessage{Method: method})
	}
	if sent.Len() != 0 {
		t.Fatalf("effect notifications reached upstream: %s", sent.String())
	}
}

func TestRunnerPromptOnlyCancelsNativePermissionOnWire(t *testing.T) {
	wire := newPromptPermissionWire(t, false, promptOnlyRunnerConfig(t))
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	resp, err := wire.agent.CallRaw(ctx, "session/request_permission", json.RawMessage(`{
		"sessionId":"wire-owned-session",
		"toolCall":{"toolCallId":"wire-tool","title":"Read file"},
		"options":[{"optionId":"allow","name":"Allow once","kind":"allow_once"}]
	}`))
	select {
	case request := <-wire.permissions:
		t.Fatalf("native permission request reached upstream: %s", request.Params)
	default:
	}
	if err != nil || resp == nil {
		t.Fatalf("native permission did not settle locally: %v", err)
	}
	if resp.Error != nil || string(resp.Result) != `{"outcome":{"outcome":"cancelled"}}` {
		t.Fatalf("native permission returned result %s, RPC error %+v; want cancelled", resp.Result, resp.Error)
	}
}

func TestRunnerPromptOnlySettlesWithoutClientApproval(t *testing.T) {
	wire := newPromptPermissionWire(t, false, promptOnlyRunnerConfig(t))
	result := startWirePrompt(wire)
	select {
	case request := <-wire.permissions:
		t.Fatalf("background prompt requested client approval via %q", request.Method)
	case response := <-result:
		if response == nil || response.Error != nil {
			t.Fatalf("background prompt did not settle successfully: %+v", response)
		}
		var outcome struct {
			StopReason  string `json:"stopReason"`
			ToolRefused bool   `json:"toolRefused"`
		}
		if err := json.Unmarshal(response.Result, &outcome); err != nil || outcome.StopReason != "end_turn" || !outcome.ToolRefused {
			t.Fatalf("background prompt did not settle with a denied write: %s (%v)", response.Result, err)
		}
	case <-time.After(time.Second):
		t.Fatal("background prompt waited for client approval")
	}
	if _, err := os.Stat(filepath.Join(wire.root, "answer.txt")); !os.IsNotExist(err) {
		t.Fatalf("denied write changed workspace: %v", err)
	}

	var init struct {
		ClientCapabilities struct {
			FS       map[string]bool `json:"fs"`
			Terminal bool            `json:"terminal"`
		} `json:"clientCapabilities"`
	}
	if err := json.Unmarshal(wire.initialize, &init); err != nil || init.ClientCapabilities.FS["readTextFile"] ||
		init.ClientCapabilities.FS["writeTextFile"] || init.ClientCapabilities.Terminal {
		t.Fatalf("background runner advertised tools: %s (%v)", wire.initialize, err)
	}
}
