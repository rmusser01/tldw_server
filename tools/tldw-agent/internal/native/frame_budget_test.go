package native

import (
	"bytes"
	"encoding/binary"
	"strings"
	"testing"

	"github.com/tldw/tldw-agent/internal/config"
)

func TestNativeOversizeResponseIsCorrelated(t *testing.T) {
	var in, out bytes.Buffer
	cfg := config.Default()
	cfg.Server.LLMEndpoint = strings.Repeat("\n", MaxMessageSize/2)
	for _, req := range []Request{{ID: "first", Type: "config"}, {ID: "next", Type: "ping"}} {
		if err := WriteJSON(&in, req); err != nil {
			t.Fatal(err)
		}
	}
	h := Handler{config: cfg, stdin: &in, stdout: &out}
	if err := h.Run(); err != nil {
		t.Fatal(err)
	}
	if out.Len() > 1024 {
		t.Fatalf("overflow reply size %d", out.Len())
	}
	var first, second Response
	if err := ReadJSON(&out, &first); err != nil || first.OK || first.ID != "first" || first.Error == nil || first.Error.Code != "response_too_large" {
		t.Fatalf("missing first error %+v, err=%v", first, err)
	}
	if err := ReadJSON(&out, &second); err != nil || !second.OK || second.ID != "next" {
		t.Fatal("missing second response")
	}
}
func TestNativeFrameBudget(t *testing.T) {
	for _, size := range []int{MaxMessageSize - 1, MaxMessageSize, MaxMessageSize + 1} {
		var buf bytes.Buffer
		frame := bytes.Repeat([]byte("x"), size)
		err := WriteMessage(&buf, frame)
		if size > MaxMessageSize {
			if err == nil || buf.Len() != 0 {
				t.Fatal("partial oversized write")
			}
			if err := binary.Write(&buf, binary.LittleEndian, uint32(size)); err != nil {
				t.Fatal(err)
			}
			buf.Write(frame)
			if _, err := ReadMessage(&buf); err == nil || buf.Len() != size {
				t.Fatal("read oversized body")
			}
		} else if got, err := ReadMessage(&buf); err != nil || !bytes.Equal(got, frame) {
			t.Fatal("round trip failed")
		}
	}
}

func TestNativeOversizeLengthTerminatesBeforeBody(t *testing.T) {
	var in, out bytes.Buffer
	if err := binary.Write(&in, binary.LittleEndian, uint32(MaxMessageSize+1)); err != nil {
		t.Fatal(err)
	}
	in.WriteString("unread")
	h := Handler{stdin: &in, stdout: &out}
	if err := h.Run(); err == nil || in.String() != "unread" {
		t.Fatalf("invalid frame: err=%v, remaining=%d", err, in.Len())
	}
}

func TestNativeEncodingErrorKeepsID(t *testing.T) {
	var out bytes.Buffer
	h := Handler{stdout: &out}
	if err := h.writeResponse(&Response{ID: "unencodable", OK: true, Data: make(chan int)}); err != nil {
		t.Fatal(err)
	}
	var response Response
	if err := ReadJSON(&out, &response); err != nil || response.ID != "unencodable" || response.OK || response.Error == nil || response.Error.Code != "encoding_failed" {
		t.Fatal("missing correlated encoding error")
	}
}
