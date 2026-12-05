using Documenter
using SoleDecisionTrees

DocMeta.setdocmeta!(
    SoleDecisionTrees,
    :DocTestSetup,
    :(using SoleDecisionTrees);
    recursive = true
)

makedocs(;
    modules=[SoleDecisionTrees],
    authors="Riccardo Pasini, Marco Perrotta",
    repo=Documenter.Remotes.GitHub("aclai-lab", "SoleDecisionTrees.jl"),
    sitename="SoleDecisionTrees.jl",
    format=Documenter.HTML(;
        size_threshold=4000000,
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://aclai-lab.github.io/SoleDecisionTrees.jl",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "Configurations" => "configurations.md",
        "Random forests" => "randomforest.md",
        "Split criteria" => "losses.md",
        "Decision graph" => "graph.md",
    ],
)

deploydocs(;
    repo = "github.com/aclai-lab/SoleDecisionTrees.jl",
    devbranch = "main",
    target = "build",
    branch = "gh-pages",
    versions = ["main" => "main", "stable" => "v^", "v#.#", "dev" => "dev"],
)
