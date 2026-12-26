// Package framing implements the LF-delimited transports' shared byte accounting.
package framing

import (
	"bufio"
	"bytes"
	"errors"
	"io"
)

// ControlBytes excludes the LF or CRLF terminator. JSON whitespace counts.
const ControlBytes = 1 << 20

var ErrTooLarge = errors.New("message exceeds maximum frame size")

// ReadLine consumes one frame, preserving any read-ahead. An EOF tail is
// returned with io.EOF for protocols that accept it. Oversize is terminal.
func ReadLine(r *bufio.Reader) ([]byte, error) {
	var line []byte
	for {
		// ReadSlice can block waiting for a full buffer after the first excess
		// byte. Inspect only the data available after a single successful read.
		if _, err := r.Peek(1); err != nil {
			if len(line) > ControlBytes {
				return nil, ErrTooLarge
			}
			return line, err
		}
		chunk, _ := r.Peek(r.Buffered())
		end := bytes.IndexByte(chunk, '\n')
		if end >= 0 {
			chunk = chunk[:end]
		}
		n := len(line) + len(chunk)
		if n > ControlBytes && (n > ControlBytes+1 || (len(chunk) > 0 && chunk[len(chunk)-1] != '\r')) {
			return nil, ErrTooLarge
		}
		line = append(line, chunk...)
		if end >= 0 {
			_, _ = r.Discard(end + 1)
			return bytes.TrimSuffix(line, []byte{'\r'}), nil
		}
		_, _ = r.Discard(len(chunk))
	}
}

// WriteLine checks the complete encoded payload before emitting any bytes.
func WriteLine(w io.Writer, data []byte, limit int) error {
	if len(data) > limit {
		return ErrTooLarge
	}
	if bytes.IndexByte(data, '\n') >= 0 {
		return errors.New("message contains embedded newline")
	}
	n, err := w.Write(append(data, '\n'))
	if err == nil && n != len(data)+1 {
		return io.ErrShortWrite
	}
	return err
}
