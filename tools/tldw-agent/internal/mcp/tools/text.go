package tools

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

var errFileTooLarge = errors.New("file too large")

// scanTextFile applies one file budget to reads and grep. A visitor can stop
// early after its last requested line or match. Lines are numbered from one.
func scanTextFile(path string, limit int64, visit func(int, string) bool) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		return 0, fmt.Errorf("failed to stat file: %w", err)
	}
	if info.IsDir() {
		return 0, errors.New("path is a directory, not a file")
	}
	if !info.Mode().IsRegular() {
		return 0, errors.New("path is not a regular file")
	}
	if info.Size() > limit {
		return 0, fmt.Errorf("%w: %d bytes (max %d)", errFileTooLarge, info.Size(), limit)
	}
	file, err := os.Open(path)
	if err != nil {
		return 0, fmt.Errorf("failed to open file: %w", err)
	}
	defer file.Close()

	// Read at most one extra byte to detect growth after stat. The scanner
	// needs that same headroom to see EOF on an exact-limit unterminated line.
	input := &io.LimitedReader{R: file, N: min(limit, math.MaxInt64-1) + 1}
	scanner := bufio.NewScanner(input)
	scanner.Buffer(nil, int(min(input.N, math.MaxInt)))
	for number := 1; scanner.Scan(); number++ {
		if input.N == 0 || !visit(number, scanner.Text()) {
			break
		}
	}
	if input.N == 0 {
		return 0, errFileTooLarge
	}
	if err := scanner.Err(); err != nil {
		return 0, fmt.Errorf("failed to read file: %w", err)
	}
	return info.Size(), nil
}
