package tools

import (
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/workspace"
)

func textFixture(t *testing.T, limit int64, files map[string]string) (*FSTools, *SearchTools) {
	t.Helper()
	cfg := config.Default()
	cfg.Workspace.DefaultRoot = t.TempDir()
	cfg.Workspace.MaxFileSizeBytes = limit
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(cfg.Workspace.DefaultRoot, name), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	session := workspace.NewSession(cfg)
	return NewFSTools(cfg, session), NewSearchTools(cfg, session)
}

func TestReadAndGrepRespectTextLimit(t *testing.T) {
	for _, size := range []int{12, 64 * 1024, 100 * 1024} {
		line := strings.Repeat("x", size-3) + "hit"
		body := "hit\r\n" + line
		fs, search := textFixture(t, int64(len(body)), map[string]string{"generated.txt": body})
		read, err := fs.Read(map[string]interface{}{"path": "generated.txt", "start_line": float64(2), "end_line": float64(2)})
		if err != nil || !read.OK || read.Data.(map[string]interface{})["content"] != line || read.Data.(map[string]interface{})["size"] != int64(len(body)) {
			t.Errorf("read size %d: %v, %s", size, err, read.Error)
		}
		found, err := search.Grep(map[string]interface{}{"pattern": "hit"})
		if err != nil || !found.OK {
			t.Fatal(err)
		}
		matches := found.Data.(map[string]interface{})["matches"].([]GrepMatch)
		if len(matches) != 2 || matches[0].Line != 1 || matches[1].Line != 2 || matches[1].Column != size-2 {
			t.Errorf("grep size %d: %+v", size, matches)
		}
	}
}

func TestGrepReportsSkippedFiles(t *testing.T) {
	fs, search := textFixture(t, 4, map[string]string{"ok.txt": "hit\n", "big.txt": "hitxx"})
	read, err := fs.Read(map[string]interface{}{"path": "big.txt"})
	if err != nil || read.OK || !strings.Contains(read.Error, "file too large") {
		t.Fatalf("read: %+v %v", read, err)
	}
	result, err := search.Grep(map[string]interface{}{"pattern": "hit", "paths": []interface{}{"ok.txt", "big.txt", "missing.txt"}})
	if err != nil || !result.OK {
		t.Fatal(err)
	}
	data := result.Data.(map[string]interface{})
	if data["total_matches"] != 1 || data["files_searched"] != 1 || data["skipped_too_large"] != 1 || data["skipped_unreadable"] != 1 {
		t.Fatalf("unexpected grep totals: %+v", data)
	}
}

func TestGrepBudgetAcrossFiles(t *testing.T) {
	_, search := textFixture(t, 200*1024, map[string]string{"first.txt": "x", "dense.txt": strings.Repeat("x", 100*1024)})
	result, err := search.Grep(map[string]interface{}{"pattern": "x", "paths": []interface{}{"first.txt", "dense.txt"}, "max_results": float64(1)})
	if err != nil || !result.OK {
		t.Fatalf("first page: %v %v", result, err)
	}
	data := result.Data.(map[string]interface{})
	if data["files_searched"] != 1 || data["total_matches"] != 1 || data["truncated"] != true {
		t.Fatalf("unexpected first page: %+v %v", result, err)
	}
}

func TestDenseLineAllocationsFollowPageBudget(t *testing.T) {
	_, search := textFixture(t, 64*1024, map[string]string{"dense.txt": strings.Repeat("x", 60000)})
	pattern := regexp.MustCompile("x")
	path := filepath.Join(search.session.Root(), "dense.txt")
	allocs := testing.AllocsPerRun(4, func() {
		matches, err := search.searchFile(path, pattern, 1)
		if err != nil || len(matches) != 1 || matches[0].Column != 1 {
			t.Fatalf("unexpected dense page: %v, %v", matches, err)
		}
	})
	// Allow headroom for scanner, regexp and filesystem overhead, never one allocation per occurrence.
	t.Logf("one-result page for 60000 hits: %.0f allocations", allocs)
	if allocs > 500 {
		t.Fatalf("one-result search made %.0f allocations for 60000 hits", allocs)
	}
}

func TestScanDetectsGrowthBeyondLimit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "growing.txt")
	if err := os.WriteFile(path, []byte("a\n"), 0600); err != nil {
		t.Fatal(err)
	}
	calls := 0
	_, err := scanTextFile(path, 4, func(n int, line string) bool {
		calls++
		if n == 1 {
			f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0600)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			if _, err := f.WriteString("bcd"); err != nil {
				t.Fatal(err)
			}
		}
		return true
	})
	if !errors.Is(err, errFileTooLarge) || calls != 1 {
		t.Fatalf("expected only initial line, got %d calls, %v", calls, err)
	}
}

func TestScanExactLimitWithoutDelimiter(t *testing.T) {
	for _, n := range []int{0, 1, 64 * 1024, 100 * 1024} {
		line := strings.Repeat("x", n)
		fs, _ := textFixture(t, int64(n), map[string]string{"exact.txt": line})
		result, err := fs.Read(map[string]interface{}{"path": "exact.txt"})
		if err != nil || !result.OK || result.Data.(map[string]interface{})["content"] != line {
			t.Fatalf("exact %d: %v, %s", n, err, result.Error)
		}
	}
}

func TestGrepPreviewPreservesUTF8(t *testing.T) {
	padding := strings.Repeat("界", 24000)
	_, search := textFixture(t, 200*1024, map[string]string{"unicode.txt": padding + "hit" + padding})
	matches, err := search.searchFile(filepath.Join(search.session.Root(), "unicode.txt"), regexp.MustCompile("hit"), 1)
	if err != nil || len(matches) != 1 || !utf8.ValidString(matches[0].Preview) || !strings.Contains(matches[0].Preview, "hit") {
		t.Fatalf("preview must be valid UTF-8 with the match: %v %v", matches, err)
	}
}

func TestReadPreservesEmptyLinesAndNormalizesCRLF(t *testing.T) {
	fs, _ := textFixture(t, 64, map[string]string{"lines.txt": "\r\n\r\nx\r\n\n"})
	result, err := fs.Read(map[string]interface{}{"path": "lines.txt"})
	if err != nil || !result.OK || result.Data.(map[string]interface{})["content"] != "\n\nx\n" {
		t.Fatalf("lines: %v %v", result, err)
	}
}

func TestGrepPreviewCapsLongMatchBytesPreservingUTF8(t *testing.T) {
	longMatch := strings.Repeat("界", 200) // 600 bytes
	line := "prefix-" + longMatch + "-suffix"
	_, search := textFixture(t, 200*1024, map[string]string{"longmatch.txt": line})
	matches, err := search.searchFile(filepath.Join(search.session.Root(), "longmatch.txt"), regexp.MustCompile("界+"), 1)
	if err != nil || len(matches) != 1 {
		t.Fatalf("expected 1 match, got %v %v", matches, err)
	}
	if len(matches[0].Preview) > 206 || !utf8.ValidString(matches[0].Preview) {
		t.Fatalf("expected valid UTF-8 preview <= 206 bytes, got len=%d valid=%v", len(matches[0].Preview), utf8.ValidString(matches[0].Preview))
	}
}

func TestFSReadStopsAtEndLine(t *testing.T) {
	fs, _ := textFixture(t, 64*1024, map[string]string{"multi.txt": "line1\nline2\nline3\nline4\n"})
	result, err := fs.Read(map[string]interface{}{"path": "multi.txt", "start_line": float64(1), "end_line": float64(2)})
	if err != nil || !result.OK {
		t.Fatalf("read failed: %v %+v", err, result)
	}
	data := result.Data.(map[string]interface{})
	if data["content"] != "line1\nline2" || data["line_count"] != 2 {
		t.Fatalf("unexpected read result: %+v", data)
	}
}
