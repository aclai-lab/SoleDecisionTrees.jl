parameter(::Atom{U}) where U = U
# ---------------------------------------------------------------------------- #
#                               Node constructs                                #
# ---------------------------------------------------------------------------- #
struct Node{R,T,U,S<:Atom{U}}
    data::S
    depth::R
    impurity::T

    function Node(
        f_idx::R,
        threshold::T,
        vname::String,
        depth::R,
        impurity::T
    ) where {R<:Unsigned,T<:Float}
        feature = VariableValue(f_idx, vname)
        atom = Atom(ScalarCondition(feature, TestOperator, threshold))
        new{R,T,parameter(atom),typeof(atom)}(atom, depth, impurity)
    end

    function Node(
        classname::String,
        depth::R,
        impurity::T
    ) where {R<:Unsigned,T<:Float}
        condition = Atom(ConstantModel(classname))
        new{R,T,parameter(condition),typeof(condition)}(condition, depth, impurity)
    end

    function Node(
        value::T,
        depth::R,
        impurity::T
    ) where {R<:Unsigned,T<:Float}
        condition = Atom(ConstantModel(value))
        new{R,T,parameter(condition),typeof(condition)}(condition, depth, impurity)
    end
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
