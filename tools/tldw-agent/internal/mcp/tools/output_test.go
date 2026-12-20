package tools

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/workspace"
)

// TestOutputFixture only emits inert output when invoked by the test below.
func TestOutputFixture(t *testing.T) {
	if os.Getenv("TLDW_TEST_MCP_OUTPUT") != "1" {
		return
	}
	chunk := bytes.Repeat([]byte("x"), 32768)
	fmt.Fprint(os.Stdout, "one🌱")
	fmt.Fprint(os.Stderr, "two🌱")
	for i := 0; i < 64; i++ {
		if _, err := os.Stdout.Write(chunk); err != nil {
			os.Exit(8)
		}
		if _, err := os.Stderr.Write(chunk); err != nil {
			os.Exit(9)
		}
	}
	os.Exit(7)
}

func TestCommandDrainsBothStreamsAtRuneBoundary(t *testing.T) {
	t.Setenv("TLDW_TEST_MCP_OUTPUT", "1")
	binary, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cfg := config.Default()
	if runtime.GOOS == "windows" {
		cfg.Execution.Shell = "cmd"
	}
	cfg.Execution.MaxOutputBytes = 5
	tool := NewExecTools(cfg, workspace.NewSession(cfg))
	result, err := tool.executeCommand(fmt.Sprintf(`"%s" -test.run=TestOutputFixture`, binary), t.TempDir(), 15*time.Second, nil)
	if err != nil {
		t.Fatal(err)
	}
	if result.ExitCode != 7 || !result.Truncated || result.Stdout != "one" || result.Stderr != "two" {
		t.Fatalf("exit=%d truncated=%v stdout=%q stderr=%q", result.ExitCode, result.Truncated, result.Stdout, result.Stderr)
	}
}

func TestDiffPreservesCompleteRunesBeforeByteLimit(t *testing.T) {
	cfg := config.Default()
	cfg.Workspace.DefaultRoot = t.TempDir()
	// Keep this fixture isolated even when launched from a Git hook.
	gitDir := filepath.Join(cfg.Workspace.DefaultRoot, ".git")
	t.Setenv("GIT_DIR", gitDir)
	t.Setenv("GIT_WORK_TREE", cfg.Workspace.DefaultRoot)
	t.Setenv("GIT_INDEX_FILE", filepath.Join(gitDir, "index"))
	tool := NewGitTools(cfg, workspace.NewSession(cfg))
	git := func(args ...string) []byte {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = cfg.Workspace.DefaultRoot
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	git("init", "-q")
	// Vary the offset so at least one rune straddles byte 100000 regardless of Git's header width.
	for _, prefix := range []string{"", "x"} {
		content := prefix + strings.Repeat("🌱", 30000) + "\n"
		if err := os.WriteFile(filepath.Join(cfg.Workspace.DefaultRoot, "fixture.txt"), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
		git("add", "fixture.txt")
		reference := git("diff", "--staged")
		if len(reference) <= 100000 {
			t.Fatalf("small diff: %d bytes", len(reference))
		}
		result, err := tool.Diff(map[string]interface{}{"staged": true})
		if err != nil || !result.OK {
			t.Fatalf("diff=%v err=%v", result, err)
		}
		data := result.Data.(map[string]interface{})
		expected := strings.ToValidUTF8(string(reference[:100000]), "")
		if data["truncated"] != true || data["diff"] != expected {
			t.Fatalf("unexpected diff boundary, got %d bytes, want %d", len(data["diff"].(string)), len(expected))
		}
	}
}

func TestOutputPrefixCountsAndDiscardsOverflow(t *testing.T) {
	capture := &outputPrefix{limit: 5}
	for _, part := range []string{"a\xf0", "\x9f\x8c", "\xb1"} {
		if n, err := capture.Write([]byte(part)); n != len(part) || err != nil {
			t.Fatalf("write=%d err=%v", n, err)
		}
	}
	if capture.truncated() || capture.String() != "a🌱" {
		t.Fatalf("unexpected exact prefix %q", capture.String())
	}
	chunk := bytes.Repeat([]byte("x"), 1<<20)
	if n := testing.AllocsPerRun(100, func() { _, _ = capture.Write(chunk) }); n != 0 {
		t.Fatalf("allocations per discarded write = %v", n)
	}
	if capture.seen != 5+101*int64(len(chunk)) || !capture.truncated() || capture.String() != "a🌱" {
		t.Fatalf("received %d bytes and retained %q", capture.seen, capture.String())
	}
}
