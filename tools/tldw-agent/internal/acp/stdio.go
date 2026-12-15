package acp

import (
	"bufio"
	"bytes"
	"fmt"
	"io"

	"github.com/tldw/tldw-agent/internal/framing"
)

const (
	// MaxMessageSize caps ACP stdio messages to 1MB.
	MaxMessageSize = framing.ControlBytes
)

// ReadLineMessage reads a single JSON-RPC message delimited by a newline.
func ReadLineMessage(r *bufio.Reader) ([]byte, error) {
	for {
		line, err := framing.ReadLine(r)
		if err != nil && err != io.EOF {
			return nil, fmt.Errorf("read message: %w", err)
		}

		trimmed := bytes.TrimSpace(line)
		if len(trimmed) == 0 {
			if err == io.EOF {
				return nil, err
			}
			continue
		}

		return trimmed, nil
	}
}

// WriteLineMessage writes a single JSON-RPC message followed by a newline.
func WriteLineMessage(w io.Writer, data []byte) error {
	if err := validateLineMessage(data); err != nil {
		return err
	}
	return writeValidatedLine(w, data)
}

func validateLineMessage(data []byte) error {
	if len(data) == 0 {
		return fmt.Errorf("message is empty")
	}
	if bytes.Contains(data, []byte{'\n'}) {
		return fmt.Errorf("message contains embedded newline")
	}
	if len(data) > MaxMessageSize {
		return fmt.Errorf("message length %d exceeds maximum %d", len(data), MaxMessageSize)
	}
	return nil
}

func writeValidatedLine(w io.Writer, data []byte) error {
	return framing.WriteLine(w, data, MaxMessageSize)
}
