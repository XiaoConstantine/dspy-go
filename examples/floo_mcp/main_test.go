package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"strings"
	"sync"
	"testing"
	"time"
)

// Exercise the actual HTTP-to-stdio bridge, MCP registration, listing and
// execution against a local fixture. These tests need the same bridge
// installation as the example and make no live Floo requests.
func TestRun(t *testing.T) {
	if _, err := exec.LookPath("mcp-remote"); err != nil {
		t.Skip("install mcp-remote@0.14.3 to run the bridge integration tests")
	}
	t.Setenv("NO_PROXY", "127.0.0.1,localhost")
	t.Setenv("no_proxy", "127.0.0.1,localhost")
	for _, mode := range []string{"list", "call", "tool_error", "missing_key"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			var mu sync.Mutex
			seen := map[string]bool{}
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					ID     any            `json:"id"`
					Method string         `json:"method"`
					Params map[string]any `json:"params"`
				}
				if r.Method != http.MethodPost {
					w.WriteHeader(http.StatusMethodNotAllowed)
					return
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Errorf("decode request: %v", err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				if r.Header.Get("User-Agent") != userAgent {
					t.Errorf("%s User-Agent = %q", req.Method, r.Header.Get("User-Agent"))
				}
				if r.Header.Get("Authorization") != "Bearer test-floo-key" {
					t.Errorf("%s Authorization = %q", req.Method, r.Header.Get("Authorization"))
				}
				mu.Lock()
				seen[req.Method] = true
				mu.Unlock()
				if req.ID == nil {
					w.WriteHeader(http.StatusAccepted)
					return
				}
				var result any
				switch req.Method {
				case "initialize":
					result = map[string]any{"protocolVersion": "2024-11-05", "capabilities": map[string]any{"tools": map[string]any{}}, "serverInfo": map[string]any{"name": "fixture", "version": "1"}}
				case "tools/list":
					result = map[string]any{"tools": []any{
						map[string]any{"name": "list_apps", "description": "List Floo apps", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{}}},
					}}
				case "tools/call":
					if req.Params["name"] != "list_apps" {
						t.Errorf("selected tool = %v, want list_apps", req.Params["name"])
					}
					result = map[string]any{"content": []any{map[string]any{"type": "text", "text": "app-one"}}, "isError": mode == "tool_error"}
				default:
					t.Errorf("unexpected method: %s", req.Method)
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": result})
			}))
			defer server.Close()

			apiKey := "test-floo-key"
			toolName := "list_apps"
			if mode == "list" {
				toolName = ""
			}
			if mode == "missing_key" {
				apiKey = ""
			}
			var output bytes.Buffer
			err := run(ctx, server.URL, apiKey, toolName, "{}", &output)
			switch mode {
			case "list":
				if err != nil || !strings.Contains(output.String(), "list_apps") {
					t.Fatalf("run: %v, output: %q", err, output.String())
				}
			case "call":
				if err != nil || !strings.Contains(output.String(), "app-one") {
					t.Fatalf("run: %v, output: %q", err, output.String())
				}
			default:
				if err == nil || output.Len() != 0 {
					t.Fatalf("failed run must return an error without output: %v, %q", err, output.String())
				}
			}
			if mode == "missing_key" {
				return
			}
			mu.Lock()
			defer mu.Unlock()
			for _, method := range []string{"initialize", "tools/list"} {
				if !seen[method] {
					t.Errorf("missing actual HTTP request for %s", method)
				}
			}
			if mode != "list" && !seen["tools/call"] {
				t.Error("missing actual HTTP request for tools/call")
			}
		})
	}
}
