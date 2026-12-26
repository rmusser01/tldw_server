package tools

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/workspace"
)

func TestRecursiveWorkspaceCreation(t *testing.T) {
	cfg := config.Default()
	root := t.TempDir()
	cfg.Workspace.DefaultRoot = root
	handler := NewFSTools(cfg, workspace.NewSession(cfg))
	for _, name := range []string{"new/path/dir", ".notes/a/b", "..local/cache", "new/path/dir"} {
		result, err := handler.Mkdir(map[string]interface{}{"path": name})
		if err != nil || !result.OK {
			t.Fatalf("mkdir %s: %v %v", name, result, err)
		}
		if info, err := os.Stat(filepath.Join(root, name)); err != nil || !info.IsDir() {
			t.Fatalf("missing directory %s", name)
		}
	}
	for _, text := range []string{"first version", "short"} {
		name := "docs/new/nested/file.txt"
		result, err := handler.Write(map[string]interface{}{"path": name, "content": text})
		if err != nil || !result.OK {
			t.Fatalf("write: %v %v", result, err)
		}
		data, err := os.ReadFile(filepath.Join(root, name))
		if err != nil || string(data) != text {
			t.Fatalf("read %q: %v", data, err)
		}
	}
}

func TestWorkspaceCreationPolicy(t *testing.T) {
	cfg := config.Default()
	root := t.TempDir()
	cfg.Workspace.DefaultRoot = root
	cfg.Workspace.BlockedPaths = append(cfg.Workspace.BlockedPaths, "private")
	handler := NewFSTools(cfg, workspace.NewSession(cfg))
	for _, name := range []string{"private/sub/file", "nested/new/.env", "../sibling/file"} {
		result, err := handler.Write(map[string]interface{}{"path": name, "content": "test"})
		if err != nil || result.OK {
			t.Fatalf("expected rejection for %s: %v %v", name, result, err)
		}
	}
	if entries, err := os.ReadDir(root); err != nil || len(entries) != 0 {
		t.Fatalf("unexpected directory change: %v %v", entries, err)
	}
}

func TestWorkspaceCreationExistingLinks(t *testing.T) {
	cfg := config.Default()
	root, other := t.TempDir(), t.TempDir()
	cfg.Workspace.DefaultRoot = root
	handler := NewFSTools(cfg, workspace.NewSession(cfg))
	for name, target := range map[string]string{"local": root, "external": other, "unresolved": filepath.Join(root, "absent")} {
		if err := os.Symlink(target, filepath.Join(root, name)); err != nil {
			t.Skipf("links unavailable: %v", err)
		}
		result, err := handler.Mkdir(map[string]interface{}{"path": name + "/nested/new"})
		if err != nil || result.OK != (name == "local") {
			t.Fatalf("mkdir through %s: %v %v", name, result, err)
		}
	}
	if entries, err := os.ReadDir(other); err != nil || len(entries) != 0 {
		t.Fatalf("outside directory changed: %v %v", entries, err)
	}
}
