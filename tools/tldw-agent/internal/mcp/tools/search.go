package tools

import (
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/tldw/tldw-agent/internal/config"
	"github.com/tldw/tldw-agent/internal/types"
	"github.com/tldw/tldw-agent/internal/workspace"
)

// SearchTools implements search-related MCP tools.
type SearchTools struct {
	config  *config.Config
	session *workspace.Session
}

// NewSearchTools creates a new SearchTools instance.
func NewSearchTools(cfg *config.Config, session *workspace.Session) *SearchTools {
	return &SearchTools{
		config:  cfg,
		session: session,
	}
}

// GrepMatch represents a single grep match.
type GrepMatch struct {
	Path    string `json:"path"`
	Line    int    `json:"line"`
	Column  int    `json:"column"`
	Preview string `json:"preview"`
}

// Grep searches file contents using a regex pattern.
func (t *SearchTools) Grep(args map[string]interface{}) (*types.ToolResult, error) {
	pattern, ok := args["pattern"].(string)
	if !ok || pattern == "" {
		return &types.ToolResult{
			OK:    false,
			Error: "pattern is required",
		}, nil
	}

	// Parse optional arguments
	var searchPaths []string
	if paths, ok := args["paths"].([]interface{}); ok {
		for _, p := range paths {
			if s, ok := p.(string); ok {
				searchPaths = append(searchPaths, s)
			}
		}
	}

	globPattern := ""
	if g, ok := args["glob"].(string); ok {
		globPattern = g
	}

	caseSensitive := true
	if cs, ok := args["case_sensitive"].(bool); ok {
		caseSensitive = cs
	}

	maxResults := 100
	if m, ok := args["max_results"].(float64); ok {
		maxResults = int(m)
	}

	// Compile regex
	regexFlags := ""
	if !caseSensitive {
		regexFlags = "(?i)"
	}
	re, err := regexp.Compile(regexFlags + pattern)
	if err != nil {
		return &types.ToolResult{
			OK:    false,
			Error: fmt.Sprintf("invalid regex pattern: %v", err),
		}, nil
	}

	// Default to workspace root if no paths specified
	if len(searchPaths) == 0 {
		searchPaths = []string{"."}
	}

	matches := []GrepMatch{}
	filesSearched := 0
	tooLarge, unreadable := 0, 0

	for _, searchPath := range searchPaths {
		if len(matches) >= maxResults {
			break
		}
		absPath, err := t.session.ResolvePath(searchPath)
		if err != nil {
			unreadable++
			continue
		}

		err = filepath.WalkDir(absPath, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				unreadable++
				return nil
			}

			// Skip directories
			if d.IsDir() {
				// Skip hidden directories
				if strings.HasPrefix(d.Name(), ".") {
					return filepath.SkipDir
				}
				// Skip common large directories
				if d.Name() == "node_modules" || d.Name() == "vendor" || d.Name() == "__pycache__" {
					return filepath.SkipDir
				}
				return nil
			}

			// Apply glob filter
			if globPattern != "" {
				matched, _ := filepath.Match(globPattern, d.Name())
				if !matched {
					return nil
				}
			}

			// Skip binary files (simple heuristic)
			if isBinaryFile(d.Name()) {
				return nil
			}

			// Search file
			fileMatches, err := t.searchFile(path, re, maxResults-len(matches))
			switch {
			case errors.Is(err, errFileTooLarge):
				tooLarge++
			case err != nil:
				unreadable++
			default:
				filesSearched++
			}

			// Preserve matches already observed if a later read failed.
			// Convert paths to relative
			root := t.session.Root()
			for i := range fileMatches {
				relPath, _ := filepath.Rel(root, fileMatches[i].Path)
				fileMatches[i].Path = relPath
			}

			matches = append(matches, fileMatches...)

			// Stop if we have enough matches
			if len(matches) >= maxResults {
				return filepath.SkipAll
			}

			return nil
		})
		if err != nil && err != filepath.SkipAll {
			unreadable++
		}
	}

	return &types.ToolResult{
		OK: true,
		Data: map[string]interface{}{
			"matches":            matches,
			"total_matches":      len(matches),
			"files_searched":     filesSearched,
			"skipped_too_large":  tooLarge,
			"skipped_unreadable": unreadable,
			"truncated":          len(matches) >= maxResults,
		},
	}, nil
}

// searchFile searches a single file for the pattern.
func (t *SearchTools) searchFile(path string, re *regexp.Regexp, maxMatches int) ([]GrepMatch, error) {
	if maxMatches <= 0 {
		return nil, nil
	}
	var matches []GrepMatch
	_, err := scanTextFile(path, t.config.Workspace.MaxFileSizeBytes, func(lineNum int, line string) bool {
		for _, loc := range re.FindAllStringIndex(line, maxMatches-len(matches)) {
			// Truncate preview if too long
			preview := line
			if len(preview) > 200 {
				const maxPreviewBytes = 200
				start := max(0, loc[0]-50)
				end := min(len(line), min(loc[1]+50, start+maxPreviewBytes))
				// Regex indices are byte offsets; align both bounds to UTF-8 rune boundaries.
				for start < loc[0] && !utf8.RuneStart(line[start]) {
					start++
				}
				for end > start && end < len(line) && !utf8.RuneStart(line[end]) {
					end--
				}
				preview = line[start:end]
				if start > 0 {
					preview = "..." + preview
				}
				if end < len(line) {
					preview = preview + "..."
				}
			}

			matches = append(matches, GrepMatch{
				Path:    path,
				Line:    lineNum,
				Column:  loc[0] + 1, // 1-indexed
				Preview: preview,
			})
		}
		return len(matches) < maxMatches
	})
	return matches, err
}

// Glob finds files matching a glob pattern.
func (t *SearchTools) Glob(args map[string]interface{}) (*types.ToolResult, error) {
	pattern, ok := args["pattern"].(string)
	if !ok || pattern == "" {
		return &types.ToolResult{
			OK:    false,
			Error: "pattern is required",
		}, nil
	}

	basePath := "."
	if p, ok := args["path"].(string); ok && p != "" {
		basePath = p
	}

	maxResults := 100
	if m, ok := args["max_results"].(float64); ok {
		maxResults = int(m)
	}

	// Resolve base path
	absBasePath, err := t.session.ResolvePath(basePath)
	if err != nil {
		return &types.ToolResult{
			OK:    false,
			Error: err.Error(),
		}, nil
	}

	// Find matching files
	var matches []string
	truncated := false

	err = filepath.WalkDir(absBasePath, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}

		// Skip hidden directories
		if d.IsDir() && strings.HasPrefix(d.Name(), ".") {
			return filepath.SkipDir
		}

		// Skip common large directories
		if d.IsDir() {
			if d.Name() == "node_modules" || d.Name() == "vendor" || d.Name() == "__pycache__" {
				return filepath.SkipDir
			}
			return nil
		}

		// Check if name matches pattern
		matched, err := filepath.Match(pattern, d.Name())
		if err != nil {
			return nil
		}

		if matched {
			if len(matches) >= maxResults {
				truncated = true
				return filepath.SkipAll
			}

			// Convert to relative path
			root := t.session.Root()
			relPath, _ := filepath.Rel(root, path)
			matches = append(matches, relPath)
		}

		return nil
	})

	if err != nil && err != filepath.SkipAll {
		return &types.ToolResult{
			OK:    false,
			Error: fmt.Sprintf("failed to search: %v", err),
		}, nil
	}

	return &types.ToolResult{
		OK: true,
		Data: map[string]interface{}{
			"pattern":   pattern,
			"matches":   matches,
			"count":     len(matches),
			"truncated": truncated,
		},
	}, nil
}

// isBinaryFile checks if a file is likely binary based on extension.
func isBinaryFile(name string) bool {
	binaryExts := map[string]bool{
		".exe":   true,
		".dll":   true,
		".so":    true,
		".dylib": true,
		".bin":   true,
		".o":     true,
		".a":     true,
		".obj":   true,
		".png":   true,
		".jpg":   true,
		".jpeg":  true,
		".gif":   true,
		".bmp":   true,
		".ico":   true,
		".pdf":   true,
		".zip":   true,
		".tar":   true,
		".gz":    true,
		".7z":    true,
		".rar":   true,
		".woff":  true,
		".woff2": true,
		".ttf":   true,
		".eot":   true,
		".mp3":   true,
		".mp4":   true,
		".avi":   true,
		".mov":   true,
		".wav":   true,
		".flac":  true,
	}

	ext := strings.ToLower(filepath.Ext(name))
	return binaryExts[ext]
}
