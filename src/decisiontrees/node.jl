# ---------------------------------------------------------------------------- #
#                               Node constructs                                #
# ---------------------------------------------------------------------------- #
struct Node{R<:Unsigned,T<:Float,O}
    isleaf::Bool
    feature::R
    threshold::T
    outcome::O
    depth::R
    impurity::T

    # internal node — O must be passed since it isn't inferable here
    Node(f_idx::R, threshold::T, ::String, depth::R, impurity::T, ::Type{O}) where {R<:Unsigned,T<:Float,O} =
        new{R,T,O}(false, f_idx, threshold, zero(O), depth, impurity)

    # leaf — classifier: O===R (class index), regressor: O===T
    Node(outcome::O, depth::R, impurity::T) where {R<:Unsigned,T<:Float,O} =
        new{R,T,O}(true, zero(R), zero(T), outcome, depth, impurity)

    # function Node(
    #     f_idx::R,
    #     threshold::T,
    #     vname::String,
    #     depth::R,
    #     impurity::T
    # ) where {R<:Unsigned,T<:Float}
    #     feature = VariableValue(f_idx, vname)
    #     atom = Atom(ScalarCondition(feature, TestOperator, threshold))
    #     new{R,T,typeof(atom)}(atom, depth, impurity)
    # end

    # function Node(
    #     classidx::R,
    #     depth::R,
    #     impurity::T
    # ) where {R<:Unsigned,T<:Float}
    #     condition = Atom(ConstantModel(classidx))
    #     new{R,T,typeof(condition)}(condition, depth, impurity)
    # end

    # function Node(
    #     value::T,
    #     depth::R,
    #     impurity::T
    # ) where {R<:Unsigned,T<:Float}
    #     condition = Atom(ConstantModel(value))
    #     new{R,T,typeof(condition)}(condition, depth, impurity)
    # end
end

# ---------------------------------------------------------------------------- #
mutable struct BufferNode{R,T}
    depth::R
    region::UnitRange{R}
    features::BitVector
    impurity::T
    node_id::R
    split_at::R
    l::BufferNode{R,T}
    r::BufferNode{R,T}

    function BufferNode{R,T}(
        features::BitVector,
        region::UnitRange{R},
        depth::Integer,
        node_id::Integer=one(R),
        impurity::Float=0.0,
    ) where {R,T}
        new{R,T}(
            depth,
            region,
            features,
            node_id,
            impurity
        )
    end
end

atom(n::Node, vnames::Vector{String}) =
    n.isleaf ? Atom(ConstantModel(n.outcome)) :
               Atom(ScalarCondition(VariableValue(n.feature, vnames[n.feature]), TestOperator, n.threshold))




