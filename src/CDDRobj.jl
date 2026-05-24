module CDDR
using JuMP: Model

export CDDR_Model, build!, set_linear_objective!, set_saa_objective!

include("CDDR.jl")

export preprocess, cddr, cddr_depth_1, linear_objective, linear_objective_depth_1, saa_objective, saa_objective_depth_1, linear_betas

mutable struct CDDR_Model
    model::Model

    # data
    subi_a
    subj_a
    valij_a
    betas
    ds
    T
    ps
    qs
    depth

    # derived
    productsu
    productsz

    # variables
    u
    v
    z

    function CDDR_Model()
        new()
    end
end

function build!(cddr_model::CDDR_Model)
    subi_a,subj_a,valij_a,betas,ds,T,ps,qs,depth = cddr_model.subi_a,cddr_model.subj_a,cddr_model.valij_a,cddr_model.betas,cddr_model.ds,cddr_model.T,cddr_model.ps,cddr_model.qs,cddr_model.depth

    if depth == 1
        cddr_model.u, cddr_model.v, cddr_model.z = cddr_depth_1(subi_a,subj_a,valij_a,betas,ds,T,ps,qs,cddr_model.model)
    else
        cddr_model.productsu, cddr_model.productsz = preprocess(ds,T,depth)
        cddr_model.u, cddr_model.v, cddr_model.z = cddr(subi_a,subj_a,valij_a,betas,cddr_model.productsu,cddr_model.productsz,T,ps,qs,depth,cddr_model.model)
    end
end

function set_linear_objective!(cddr_model::CDDR_Model, cost, probabilities)
    u,T,qs,depth = cddr_model.u,cddr_model.T,cddr_model.qs,cddr_model.depth

    if depth == 1
        ds = cddr_model.ds
        linear_objective_depth_1(u,cost,probabilities,ds,T,qs,cddr_model.model)
    else
        productsu = cddr_model.productsu
        linear_objective(u,cost,probabilities,productsu,T,qs,depth,cddr_model.model)
    end
end

function set_saa_objective!(cddr_model::CDDR_Model, scenarios, F)
    u,T,qs,depth = cddr_model.u,cddr_model.T,cddr_model.qs,cddr_model.depth

    if depth == 1
        saa_objective_depth_1(u,scenarios,F,T,qs,cddr_model.model)
    else
        productsu = cddr_model.productsu
        saa_objective(u,scenarios,F,productsu,T,qs,depth,cddr_model.model)
    end
end

end