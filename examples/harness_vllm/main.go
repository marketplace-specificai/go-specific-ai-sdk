// Run a downloaded agentic model served on vLLM, with the harness_contract.json from the
// download and the tools of an MCP server:
//
//	vllm serve Qwen/Qwen3-4B --enable-lora --lora-modules restaurant-agent=./adapter
//	go run ./examples/harness_vllm
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/marketplace-specificai/go-specific-ai-sdk/harness"
)

func getenv(name, fallback string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return fallback
}

func main() {
	ctx := context.Background()
	h, err := harness.NewFromEndpoint(ctx,
		getenv("VLLM_URL", "http://localhost:8000/v1"),
		getenv("VLLM_MODEL", "restaurant-agent"),
		harness.WithContractFile(getenv("HARNESS_CONTRACT", "harness_contract.json")),
		harness.WithToolProviders(harness.MCPTools(getenv("MCP_URL", "http://localhost:9000/mcp"), harness.MCPToolsOptions{})),
	)
	if err != nil {
		log.Fatal(err)
	}

	for event, err := range h.Run(ctx, "I want a cheap restaurant in the north. What is it called?") {
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s: %+v\n", event.Type(), event)
	}
}
