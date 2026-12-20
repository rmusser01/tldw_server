package acp

import (
	"bytes"
	"context"
	"runtime"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/mcp/tools"
	"github.com/tldw/tldw-agent/internal/workspace"
)

func TestTerminalTailSplitsRune(t *testing.T) {
	b := &cappedBuffer{limit: 5}
	for _, chunk := range [][]byte{[]byte("abc"), []byte("🌱"), []byte("xyz")} {
		if n, err := b.Write(chunk); n != len(chunk) || err != nil {
			t.Fatalf("write=%d err=%v", n, err)
		}
	}
	data, truncated := b.Snapshot()
	if !truncated || data != "xyz" {
		t.Fatalf("tail=%q truncated=%v", data, truncated)
	}
}

func TestTerminalTailReusesStorage(t *testing.T) {
	b := &cappedBuffer{limit: 4096}
	_, _ = b.Write(bytes.Repeat([]byte("x"), 2<<20))
	one := []byte("1")
	if n := testing.AllocsPerRun(100, func() { _, _ = b.Write(one) }); n != 0 {
		t.Fatalf("allocations per overflow write = %v", n)
	}
	data, truncated := b.Snapshot()
	if !truncated || len(data) != 4096 || !bytes.HasSuffix([]byte(data), bytes.Repeat(one, 101)) {
		t.Fatalf("size=%d truncated=%v", len(data), truncated)
	}
}

func TestTerminalTailMatchesByteWindow(t *testing.T) {
	input := []byte("one🌱two🍎three!")
	for limit := 1; limit <= len(input); limit++ {
		for step := 1; step <= len(input); step++ {
			b := &cappedBuffer{limit: limit}
			for i := 0; i < len(input); i += step {
				end := min(i+step, len(input))
				_, _ = b.Write(input[i:end])
				tail, truncated := b.Snapshot()
				expect := bytes.ToValidUTF8(input[max(0, end-limit):end], nil)
				if tail != string(expect) || truncated != (end > limit) {
					t.Fatalf("limit=%d step=%d end=%d tail=%q want=%q truncated=%v", limit, step, end, tail, expect, truncated)
				}
			}
		}
	}
}

func TestTerminalExitIncludesFinalOutput(t *testing.T) {
	cfg := config.Default()
	cfg.Workspace.DefaultRoot = t.TempDir()
	cfg.Execution.MaxOutputBytes = 0
	cfg.Execution.CustomCommands = []tools.Command{{ID: "echo", Template: "echo abcdef"}}
	want := "def\n"
	if runtime.GOOS == "windows" {
		cfg.Execution.Shell = "cmd"
		want = "ef\r\n"
	}
	manager := NewTerminalManager(cfg, workspace.NewSession(cfg))
	id, err := manager.Create("echo", []string{"abcdef"}, "", 4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = manager.Release(id) })
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if _, err := manager.WaitForExitContext(ctx, id); err != nil {
		t.Fatal(err)
	}
	data, truncated, status, err := manager.Output(id)
	if err != nil || !truncated || status == nil || status.ExitCode == nil || *status.ExitCode != 0 || data != want {
		t.Fatalf("output=%q truncated=%v status=%v err=%v", data, truncated, status, err)
	}
}

func TestTerminalTailConcurrentReaders(t *testing.T) {
	b := &cappedBuffer{limit: 80}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 512; i++ {
			_, _ = b.Write([]byte("🌱"))
		}
	}()
	for i := 0; i < 512; i++ {
		data, truncated := b.Snapshot()
		if len(data) > 80 || !utf8.ValidString(data) || (truncated && len(data) != 80) {
			t.Fatalf("partial snapshot %q, truncated=%v", data, truncated)
		}
	}
	<-done
	if data, truncated := b.Snapshot(); !truncated || len(data) != 80 {
		t.Fatalf("final snapshot %q, truncated=%v", data, truncated)
	}
}
