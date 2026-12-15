package acp

import (
	"bufio"
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestACPFrameBudget(t *testing.T) {
	for _, size := range []int{MaxMessageSize - 1, MaxMessageSize, MaxMessageSize + 1} {
		for _, suffix := range []string{"", "\n", "\r\n"} {
			data := strings.Repeat(" ", size-2) + "{}" + suffix
			r := bufio.NewReaderSize(strings.NewReader(data), 127)
			got, err := ReadLineMessage(r)
			if size > MaxMessageSize {
				if err == nil {
					t.Errorf("accepted %d bytes with %q", size, suffix)
				}
			} else if err != nil || string(got) != "{}" {
				t.Errorf("size=%d suffix=%q got=%q err=%v", size, suffix, got, err)
			}
		}
	}
	r := strings.NewReader(strings.Repeat("x", MaxMessageSize*2))
	if _, err := ReadLineMessage(bufio.NewReader(r)); err == nil || r.Len() == 0 {
		t.Fatal("waited for EOF on excessive unterminated frame")
	}
}

func TestACPTooLargeResponseKeepsConnection(t *testing.T) {
	var out bytes.Buffer
	c := NewConn(strings.NewReader(""), &out)
	id := json.RawMessage(`"first"`)
	if err := c.SendResponse(NewResultResponse(id, strings.Repeat("\n", MaxMessageSize/2))); err != nil {
		t.Fatal(err)
	}
	if err := c.SendResponse(NewResultResponse(json.RawMessage("2"), "ok")); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(&out)
	var first, second RPCResponse
	if err := dec.Decode(&first); err != nil || !bytes.Equal(first.ID, id) || first.Error == nil || first.Error.Code != ErrInternal {
		t.Fatalf("not a correlated error: %v", err)
	}
	if err := dec.Decode(&second); err != nil || string(second.ID) != "2" || second.Result != "ok" {
		t.Fatal("missing second response")
	}
}

func TestACPFrameSkipsBlankSeparators(t *testing.T) {
	r := bufio.NewReader(strings.NewReader("\n\r\n  \n{}\n"))
	msg, err := ReadLineMessage(r)
	if err != nil || string(msg) != "{}" {
		t.Fatalf("after blanks: %s err=%v", msg, err)
	}
}
