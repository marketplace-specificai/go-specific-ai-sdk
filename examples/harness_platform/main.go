// Run a deployed agentic model under the harness it was trained with, with a Go function as its tool.
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	specificai "github.com/marketplace-specificai/go-specific-ai-sdk"
	"github.com/marketplace-specificai/go-specific-ai-sdk/harness"
)

type searchArgs struct {
	Area       string `json:"area,omitempty" jsonschema:"Part of town"`
	Food       string `json:"food,omitempty" jsonschema:"Cuisine"`
	Pricerange string `json:"pricerange,omitempty" jsonschema:"cheap, moderate or expensive"`
}

var restaurants = []map[string]string{
	{"name": "Golden Wok", "area": "north", "food": "chinese", "pricerange": "cheap"},
	{"name": "Saffron", "area": "centre", "food": "indian", "pricerange": "moderate"},
}

func search(ctx context.Context, args searchArgs) (any, error) {
	wanted := map[string]string{"area": args.Area, "food": args.Food, "pricerange": args.Pricerange}
	var found []map[string]string
	for _, r := range restaurants {
		match := true
		for k, v := range wanted {
			if v != "" && r[k] != v {
				match = false
			}
		}
		if match {
			found = append(found, r)
		}
	}
	return found, nil
}

func main() {
	client, err := specificai.NewClient(
		specificai.WithBaseURL(os.Getenv("SPECIFIC_AI_BASE_URL")),
		specificai.WithAPIKey(os.Getenv("SPECIFIC_AI_API_KEY")),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer client.Close()

	ctx := context.Background()
	h, err := client.Harness(ctx,
		harness.WithTaskName("restaurant-agent"),
		harness.WithTools(harness.Func("search_restaurant", "Find restaurants.", search)),
	)
	if err != nil {
		log.Fatal(err)
	}

	conv := h.Conversation()
	for event, err := range conv.Send(ctx, "I want a cheap restaurant in the north. What is it called?") {
		if err != nil {
			log.Fatal(err)
		}
		switch e := event.(type) {
		case *harness.ToolResult:
			fmt.Printf("tool %s(%v) -> %s\n", e.Name, e.Arguments, e.Output)
		case *harness.FinalAnswer:
			fmt.Printf("answer: %s (%s after %d turns)\n", e.Answer, e.Reason, e.Turns)
		}
	}

	answer, err := conv.Ask(ctx, "What food does it serve?")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("follow-up:", answer.Answer)
}
