// Floo MCP example: discover Floo's remote tools and execute them through
// the dspy-go registry without configuring an LLM.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"sort"
	"strings"
	"time"

	"github.com/XiaoConstantine/dspy-go/pkg/tools"
	"github.com/XiaoConstantine/mcp-go/pkg/client"
	models "github.com/XiaoConstantine/mcp-go/pkg/model"
	"github.com/XiaoConstantine/mcp-go/pkg/transport"
)

const endpoint = "https://api.getfloo.com/mcp"
const userAgent = "dspy-go/floo-mcp-example"

// RegisterMCPTools supplies its own discovery timeout. Also honor the example's
// overall context, including cancellation while discovery is in flight.
type boundedClient struct {
	*client.Client
	ctx context.Context
}

func (c boundedClient) ListTools(ctx context.Context, cursor *models.Cursor) (*models.ListToolsResult, error) {
	ctx, cancel := context.WithCancel(ctx)
	stop := context.AfterFunc(c.ctx, cancel)
	defer stop()
	defer cancel()
	return c.Client.ListTools(ctx, cursor)
}

func main() {
	toolName := flag.String("tool", "", "Floo tool to call (default: list discovered tools)")
	argsJSON := flag.String("args", "{}", "JSON object of arguments for -tool")
	timeout := flag.Duration("timeout", time.Minute, "Overall execution timeout")
	flag.Parse()
	if *timeout <= 0 {
		fmt.Fprintln(os.Stderr, "timeout must be positive")
		os.Exit(1)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	ctx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()
	if err := run(ctx, endpoint, os.Getenv("FLOO_KEY"), *toolName, *argsJSON, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, serverURL, apiKey, toolName, argsJSON string, output io.Writer) error {
	if strings.TrimSpace(apiKey) == "" {
		return fmt.Errorf("FLOO_KEY is not set (see README for how to get a Floo API key)")
	}
	// Isolate any saved bridge credentials so this example always uses the
	// FLOO_KEY bearer token, even on machines with OAuth MCP connections.
	configDir, err := os.MkdirTemp("", "dspy-go-floo-mcp-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(configDir)
	// Use the documented HTTP-to-stdio bridge with the existing MCP client.
	// mcp-remote expands ${FLOO_KEY} from its environment, so the key itself
	// never appears in the bridge's command-line arguments.
	cmd := exec.CommandContext(ctx, "mcp-remote", serverURL,
		"--transport", "http-only", "--enable-proxy",
		"--header", "User-Agent: "+userAgent,
		"--header", "Authorization: Bearer ${FLOO_KEY}")
	cmd.Env = append(os.Environ(),
		"MCP_REMOTE_CONFIG_DIR="+configDir,
		"FLOO_KEY="+apiKey)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	defer stdin.Close()
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	defer stdout.Close()
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start mcp-remote (see README for installation): %w", err)
	}

	mcpClient := client.NewClient(transport.NewStdioTransport(stdout, stdin, nil),
		client.WithClientInfo("dspy-go-floo-mcp", "1.0.0"))
	defer func() {
		// Close pipes and reap the bridge before shutting down the client, so its
		// stdio reader cannot remain blocked waiting for the next message.
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		_ = stdout.Close()
		_ = mcpClient.Shutdown()
	}()
	if _, err := mcpClient.Initialize(ctx); err != nil {
		return fmt.Errorf("initialize MCP: %w", err)
	}
	registry := tools.NewInMemoryToolRegistry()
	if err := tools.RegisterMCPTools(registry, boundedClient{Client: mcpClient, ctx: ctx}); err != nil {
		return err
	}

	if toolName == "" {
		discovered := registry.List()
		sort.Slice(discovered, func(i, j int) bool { return discovered[i].Name() < discovered[j].Name() })
		for _, tool := range discovered {
			if _, err := fmt.Fprintf(output, "%s\t%s\n", tool.Name(), tool.Description()); err != nil {
				return err
			}
		}
		return nil
	}

	args := map[string]any{}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return fmt.Errorf("parse -args as a JSON object: %w", err)
	}
	tool, err := registry.Get(toolName)
	if err != nil {
		return err
	}
	result, err := tool.Execute(ctx, args)
	if err != nil {
		return err
	}
	if result.Annotations["mcp_error"] == true {
		return fmt.Errorf("%s failed: %v", toolName, result.Data)
	}
	if text, ok := result.Data.(string); ok {
		_, err = fmt.Fprintln(output, text)
		return err
	}
	encoded, err := json.MarshalIndent(result.Data, "", "  ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(output, string(encoded))
	return err
}
