package harness

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/marketplace-specificai/go-specific-ai-sdk/platform"
)

var versionSuffix = regexp.MustCompile(`\.v(\d+(?:\.\d+)?)$`)

// versionOf reads the version in a "{task_id}.v{version}" model id.
func versionOf(modelID string) *float64 {
	m := versionSuffix.FindStringSubmatch(modelID)
	if m == nil {
		return nil
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		return nil
	}
	return &v
}

func isNotFound(err error) bool { return strings.HasPrefix(err.Error(), "HTTP 404") }

// resolveTaskID returns taskID as given, or the id of the one task named taskName (within projectName).
func resolveTaskID(ctx context.Context, p *platform.Client, taskID, taskName, projectName string) (string, error) {
	if taskID != "" {
		return taskID, nil
	}
	if taskName == "" {
		return "", fmt.Errorf("%w: pass WithTaskName (or WithTaskID) to use a model deployed on the platform", ErrConfig)
	}
	groups, err := p.Tasks.List(ctx)
	if err != nil {
		return "", fmt.Errorf("%w: list tasks: %v", ErrConfig, err)
	}
	var ids []string
	projects := map[string]bool{}
	for _, g := range groups {
		if projectName != "" && g.ProjectName != projectName {
			continue
		}
		for _, t := range g.IterTasks() {
			if t.TaskName == taskName {
				ids = append(ids, t.TaskID)
				projects[fmt.Sprintf("%q", g.ProjectName)] = true
			}
		}
	}
	switch len(ids) {
	case 0:
		where := ""
		if projectName != "" {
			where = fmt.Sprintf(" in project %q", projectName)
		}
		return "", fmt.Errorf("%w: no task named %q%s", ErrConfig, taskName, where)
	case 1:
		return ids[0], nil
	}
	names := make([]string, 0, len(projects))
	for name := range projects {
		names = append(names, name)
	}
	sort.Strings(names)
	return "", fmt.Errorf("%w: several tasks are named %q (projects %s); pass WithProjectName", ErrConfig, taskName, strings.Join(names, ", "))
}

// fetchEndpoint returns the model id and chat completions base URL of the task's deployed version.
func fetchEndpoint(ctx context.Context, p *platform.Client, taskID string) (string, string, error) {
	ep, err := p.Models.GetEndpoint(ctx, taskID)
	if err != nil {
		if isNotFound(err) {
			return "", "", fmt.Errorf("%w: task %s has no deployed model: %v", ErrConfig, taskID, err)
		}
		return "", "", fmt.Errorf("%w: inference endpoint of task %s: %v", ErrConfig, taskID, err)
	}
	if ep.ModelID == "" || ep.ModelURL == "" {
		return "", "", fmt.Errorf("%w: task %s has no inference endpoint yet", ErrConfig, taskID)
	}
	url := strings.TrimRight(ep.ModelURL, "/")
	if !strings.HasSuffix(url, "/chat/completions") {
		return "", "", fmt.Errorf("%w: task %s is not a generative model; its endpoint is %s", ErrConfig, taskID, ep.ModelURL)
	}
	return ep.ModelID, strings.TrimSuffix(url, "/chat/completions"), nil
}

// fetchContract returns the harness contract of version, or of the deployed version.
func fetchContract(ctx context.Context, p *platform.Client, taskID string, version *float64) (*Contract, error) {
	data, err := p.Models.GetHarnessContract(ctx, taskID, version)
	if err != nil {
		return nil, fmt.Errorf("%w: no harness contract for task %s: %v", ErrConfig, taskID, err)
	}
	return ParseContract(data)
}
