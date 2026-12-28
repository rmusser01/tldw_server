package tools

import "strings"

// outputPrefix drains one process stream. Returning the full write length
// keeps os/exec copying even after the retained prefix reaches its budget.
type outputPrefix struct {
	limit int
	seen  int64
	buf   []byte
}

func (w *outputPrefix) Write(p []byte) (int, error) {
	w.seen += int64(len(p))
	keep := min(len(p), w.limit-len(w.buf))
	w.buf = append(w.buf, p[:keep]...)
	return len(p), nil
}

func (w *outputPrefix) truncated() bool { return w.seen > int64(w.limit) }

func (w *outputPrefix) String() string {
	// A rune can span writes. Decode only after draining, dropping a partial
	// trailing rune in the same way as guest output under a byte limit.
	return strings.ToValidUTF8(string(w.buf), "")
}
