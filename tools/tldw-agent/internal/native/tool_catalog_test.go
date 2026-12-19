package native

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/mcp"
)

func TestNativeToolCatalog(t *testing.T) {
	cfg := config.Default()
	cfg.Workspace.DefaultRoot = t.TempDir()
	server := mcp.NewServer(cfg)
	handler := NewHandler(server, cfg)
	tiers := map[string][]string{
		"read": {"workspace.list", "workspace.pwd", "workspace.chdir", "fs.list", "fs.read",
			"search.grep", "search.glob", "git.status", "git.diff", "git.log", "git.branch"},
		"write": {"fs.write", "fs.mkdir", "fs.delete", "git.add", "git.commit"},
		"exec":  {"exec.run"},
	}
	for _, req := range []Request{
		{Type: "mcp_request", Payload: json.RawMessage(`{"method":"tools/list"}`)},
		{Type: "mcp_list_tools"},
	} {
		t.Run(req.Type, func(t *testing.T) {
			response := handler.handleRequest(&req)
			tools, ok := response.Data.([]mcp.ToolDefinition)
			if !response.OK || !ok {
				t.Fatalf("list failed: %+v", response)
			}
			seen := make(map[string]string)
			for _, tool := range tools {
				if _, duplicate := seen[tool.Name]; duplicate {
					t.Errorf("duplicate %s", tool.Name)
				}
				seen[tool.Name] = tool.Tier
			}
			for tier, names := range tiers {
				for _, name := range names {
					if seen[name] != tier {
						t.Errorf("%s tier = %q, want %q", name, seen[name], tier)
					}
					delete(seen, name)
				}
			}
			if len(seen) > 0 {
				t.Errorf("unexpected tools: %v", seen)
			}
		})
	}
	// Empty arguments exercise dispatch without performing mutations or launching a configured command.
	for _, names := range tiers {
		for _, name := range names {
			t.Run(name, func(t *testing.T) {
				result, err := server.ExecuteTool(name, json.RawMessage(`{}`))
				if err != nil || result == nil {
					t.Fatalf("no handler result for %s: %v", name, err)
				}
			})
		}
	}
}

func TestNativeFileEditCompatibility(t *testing.T) {
	cfg := config.Default()
	cfg.Workspace.DefaultRoot = t.TempDir()
	handler := NewHandler(mcp.NewServer(cfg), cfg)
	for _, tc := range []struct{ name, arguments, wantError string }{
		{"fs.apply_patch", `{"patch":"sample"}`, "fs.apply_patch not yet fully implemented"},
		{"fs.write", `{"path":"file.txt"}`, "content is required"},
		{"fs.write", `{"path":"file.txt","content":"hello"}`, ""},
	} {
		payload, err := json.Marshal(MCPRequest{Method: "tools/call", ToolName: tc.name, Arguments: json.RawMessage(tc.arguments)})
		if err != nil {
			t.Fatal(err)
		}
		response := handler.handleRequest(&Request{ID: "edit", Type: "mcp_request", Payload: payload})
		result, ok := response.Data.(*mcp.ToolResult)
		if !response.OK || response.ID != "edit" || !ok || result.OK != (tc.wantError == "") || result.Error != tc.wantError {
			t.Fatalf("%s unexpected response: %+v, result %+v", tc.name, response, result)
		}
	}
	data, err := os.ReadFile(filepath.Join(cfg.Workspace.DefaultRoot, "file.txt"))
	if err != nil || string(data) != "hello" {
		t.Fatalf("file = %q, err = %v", data, err)
	}
}
