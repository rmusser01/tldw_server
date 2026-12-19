package framing

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"
	"testing/iotest"
)

func TestReadLineRejectsExcessWithoutAnotherRead(t *testing.T) {
	sentinel := errors.New("unexpected extra read")
	r := bufio.NewReader(io.MultiReader(strings.NewReader(strings.Repeat("x", ControlBytes+1)), iotest.ErrReader(sentinel)))
	if _, err := ReadLine(r); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("overflow: %v", err)
	}
}

func TestReadLineBoundariesAndReadAhead(t *testing.T) {
	for _, step := range []int{16, 67, 4096, ControlBytes + 2} {
		data := bytes.Repeat([]byte("x"), ControlBytes)
		r := bufio.NewReaderSize(io.MultiReader(bytes.NewReader(data), strings.NewReader("\r"), strings.NewReader("\n{}\n")), step)
		got, err := ReadLine(r)
		if err != nil || !bytes.Equal(got, data) {
			t.Fatalf("step=%d n=%d err=%v", step, len(got), err)
		}
		next, err := ReadLine(r)
		if err != nil || string(next) != "{}" {
			t.Fatal("lost read-ahead")
		}
	}
}

func TestWriteLineUsesEncodedLength(t *testing.T) {
	for _, n := range []int{9, 10, 11} {
		var output bytes.Buffer
		err := WriteLine(&output, bytes.Repeat([]byte("x"), n), 10)
		if n > 10 {
			if !errors.Is(err, ErrTooLarge) || output.Len() != 0 {
				t.Fatal("partial write")
			}
		} else if err != nil || output.Len() != n+1 {
			t.Fatalf("n=%d err=%v", n, err)
		}
	}
}
