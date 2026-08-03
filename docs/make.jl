using SoleDecisionTrees
using Documenter

DocMeta.setdocmeta!(SoleDecisionTrees, :DocTestSetup, :(using SoleDecisionTrees); recursive=true)

makedocs(;
    modules=[SoleDecisionTrees],
    authors="PasoStudio73 <paso.studio73@gmail.com> and contributors",
    sitename="SoleDecisionTrees.jl",
    format=Documenter.HTML(;
        canonical="https://aclai-lab.github.io/SoleDecisionTrees.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/aclai-lab/SoleDecisionTrees.jl",
    devbranch="main",
)
