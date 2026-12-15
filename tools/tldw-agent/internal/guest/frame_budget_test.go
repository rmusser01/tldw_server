package guest

import (
	"bufio"
	"bytes"
	"strings"
	"testing"
)

func TestGuestFrameBudget(t *testing.T) {
	server, err := NewServer(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	const limit = 1 << 20
	for _, n := range []int{limit - 1, limit, limit + 1} {
		frame := strings.Repeat(" ", n-2) + "{}\r\n"
		var output bytes.Buffer
		if err := server.ServeStream(strings.NewReader(frame), &output); (err != nil) != (n > limit) {
			t.Errorf("request length=%d err=%v", n, err)
		}
		var ack ReadyResponse
		if err := decodeLine(bufio.NewReaderSize(strings.NewReader(frame), 131), &ack); (err != nil) != (n > limit) {
			t.Errorf("ack length=%d err=%v", n, err)
		}
		output.Reset()
		if err := writeJSONLine(&output, strings.Repeat("a", n-2)); (err != nil) != (n > limit) || output.Len() > limit+1 {
			t.Errorf("write length=%d err=%v", n, err)
		}
	}
	for _, ack := range []bool{false, true} {
		r := strings.NewReader(strings.Repeat("x", limit*2))
		if ack {
			err = decodeLine(bufio.NewReader(r), &ReadyResponse{})
		} else {
			err = server.ServeStream(r, &bytes.Buffer{})
		}
		if err == nil || r.Len() == 0 {
			t.Errorf("ack=%t waited for EOF on excessive frame", ack)
		}
	}
}

func TestEscapedGuestResponseDoesNotConsumeFollowingRequest(t *testing.T) {
	server, err := NewServer(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	// The raw VM ID fits, but repeating '<' expands sixfold in Go JSON.
	first := `{"protocol_version":"1","type":"heartbeat","request_id":"first","vm_id":"` + strings.Repeat("<", 200000) + `"}`
	second := `{"protocol_version":"1","type":"ready","request_id":"next"}`
	var out bytes.Buffer
	if err := server.ServeStream(strings.NewReader(first+"\n"+second), &out); err != nil {
		t.Fatal(err)
	}
	if out.Len() > 1024 {
		t.Fatalf("oversize reply retained: %d", out.Len())
	}
	r := bufio.NewReader(&out)
	var failure ErrorResponse
	if err := decodeLine(r, &failure); err != nil || failure.ErrorCode != "response_too_large" || failure.RequestID != "first" {
		t.Fatalf("missing correlated error %+v %v", failure, err)
	}
	var next ReadyResponse
	if err := decodeLine(r, &next); err != nil || next.RequestID != "next" {
		t.Fatal("follow-up failed")
	}
}

func TestGuestLegacyExecBudget(t *testing.T) {
	server, err := NewServer(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	resp, failure := server.Exec(ExecRequest{RequestID: "legacy", ProtocolVersion: ProtocolVersion, Argv: []string{"/bin/echo", "ok"}})
	if failure != nil || resp.Stdout != "ok\n" || resp.Details != nil {
		t.Fatalf("unexpected response %+v, error %+v", resp, failure)
	}
	const count = 200000
	data, err := encodeMessage(&ExecResponse{RequestID: "escaped", Stdout: strings.Repeat("\x00", count)})
	if err != nil || len(data) <= 1<<20 || len(data) > 6*count+(1<<20) {
		t.Fatalf("escaped budget %d, error %v", len(data), err)
	}
}
