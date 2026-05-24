using JuMP: Model,
            @variable,
            @constraint,
            @objective,
            @expression

include("index_to_scenario.jl")
include("scenario_to_index.jl")

###############################################################################
#Inputs
###############################################################################
#Matrix A^{t tau} is given in sparse format by 
#subi_a{1,t}{1,tau}, subj_a{1,t}{1,tau}, valij_a{1,t}{1,tau}. 
#beta{1,t}{1,s}(ell,i) is beta^{t i}_{s scenario(ell)} of the paper where 
#scenario(ell) is the scenario numbered ell.
#cost{1,t} is the cost vector for stage t
#probabilities(t-1,k) is the probability of kth realization for stage t=2,..,T.
#ds(t) is the number of realizations for stage t
#T is the number of stages
#A^{t tau} has size ps(t)*qs(t) 
###############################################################################

function preprocess(ds,T,depth)
#Preprocessing
    ds = [ones(depth-1,1);ds]

    productsu = zeros(Int,T,depth)
    productsz = zeros(Int,T,depth-1)
    for s=1:T
        productsu[s,depth] = ds[s+depth-1]
        productsz[s,depth-1] = ds[s+depth-2]
        for i=1:(depth-2)
            productsu[s,depth-i] = productsu[s,depth-i+1] * ds[s+depth-i-1]
            productsz[s,depth-1-i] = productsz[s,depth-i] * ds[s+depth-2-i]
        end
        productsu[s,1] = productsu[s,2] * ds[s]
    end

    return productsu, productsz
end

function cddr(subi_a,subj_a,valij_a,betas,productsu,productsz,T,ps,qs,depth,model)
    #Variables  
    @variable(model, v[t = 1:T, s = 1:t, ell = 1:productsu[s,1], i = 1:ps[t]])
    @variable(model, u[t = 1:T, s = 1:t, ell = 1:productsu[s,1], i = 1:qs[t]])
    @variable(model, z[t = 2:T, s = 2:t, ell = 1:productsz[s,1], i = 1:ps[t]])

    #Constraints
    @constraint(model, v[1,1,1,:] .<= 0)

    for t=2:T, i=1:ps[t]
        @constraint(model, z[t,2,1,i] + v[t,1,1,i] <= 0)
    end

    for t=1:T, s=1:t, i=1:ps[t], ell=1:productsu[s,1]
        sumAu = 0
        for tau=s:t, k in findall(subi_a[t][tau] .== i)
            sumAu += u[tau,s,ell,subj_a[t][tau][k]] * valij_a[t][tau][k]
        end
        @constraint(model, v[t,s,ell,i] == sumAu - betas[t][s][ell,i])
    end
    
    for t=2:T, i=1:ps[t], ell=1:productsu[t,1]
        etas = index_to_scenario(ell, productsu[t,:], depth)
        ellz = scenario_to_index(etas[1:depth-1],productsz[t,:],depth-1)
        
        @constraint(model, z[t,t,ellz,i] >= v[t,t,ell,i])
    end
    
    for t=3:T, s=3:t, i=1:ps[t], ell=1:productsu[s-1,1]
        etas = index_to_scenario(ell,productsu[s-1,:],depth)
        etasleft = etas[1:depth-1]
        etasright = etas[2:depth]
            
        ellzl = scenario_to_index(etasleft,productsz[s-1,:],depth-1)
        ellzr = scenario_to_index(etasright,productsz[s,:],depth-1)
            
        @constraint(model, z[t,s-1,ellzl,i] >= z[t,s,ellzr,i] + v[t,s-1,ell,i])
    end

    return u, v, z
end

function linear_objective(u,cost,probabilities,productsu,T,qs,depth,model)
    #Objective
    c = zero(u)
    for t=1:T, s=1:t, ell=1:productsu[s,1]
        etas = index_to_scenario(ell,productsu[s,:],depth)
        aux = 1
        for k=max(1,depth-s+2):depth
            aux *= probabilities[s-depth+k-1,etas[k]]
        end
        for i=1:qs[t]
            c[t,s,ell,i] = aux * cost[t][i]
        end
    end

    @objective(model, Min, sum(c.*u))
end

function cddr_depth_1(subi_a,subj_a,valij_a,betas,ds,T,ps,qs,model)

    #Variables
    @variable(model, v[t = 1:T, i = 1:ps[t], s = 1:t, k = 1:ds[s]])
    @variable(model, u[t = 1:T, i = 1:qs[t], s = 1:t, k = 1:ds[s]])
    @variable(model, z[t = 2:T, i = 1:ps[t], s = 2:t])
    
    #Constraints
    @constraint(model, v[1,:,1,1] .<= 0)

    for t=1:T, s=1:t, i=1:ps[t], eta=1:ds[s]
        sumAu = 0
        for tau=s:t, k in findall(subi_a[t][tau] .== i)
            sumAu += u[tau,subj_a[t][tau][k],s,eta] * valij_a[t][tau][k]    
        end
        @constraint(model, v[t,i,s,eta] == sumAu - betas[t][s][eta,i])
    end

    for t=2:T, i=1:ps[t]
        @constraint(model, v[t,i,1,1] + sum(z[t,i,s] for s = 2:t) <= 0)
    end

    for t=2:T, i=1:ps[t], s=2:t, k=1:ds[s]
        @constraint(model, z[t,i,s] >= v[t,i,s,k])
    end

    return u, v, z
end

function linear_objective_depth_1(u,cost,probabilities,ds,T,qs,model)
    #Objective
    c=zero(u)
    for t=1:T, s=1:t, i=1:qs[t], k=1:ds[s]
        if s >= 2
            c[t,i,s,k] = cost[t][i]*probabilities[s-1,k]
        else
            c[t,i,s,k] = cost[t][i]
        end
    end

    @objective(model, Min, sum(c.*u))
end

function saa_objective(u,scenarios,F,productsu,T,qs,depth,model)
    #Objective
    L = length(scenarios)

    @expression(model, x[l=1:L, t=1:T, i=1:qs[t]],
        sum(
            begin
                etas = ones(Int, depth)
                for k=1:depth
                    idx = s - depth + k - 1
                    if idx >= 1
                        etas[k] = scenarios[l][idx]
                    else
                        etas[k] = 1
                    end
                end
                ell = scenario_to_index(etas, productsu[s,:], depth)
                u[t,s,ell,i]
            end
            for s=1:t
        )
    )

    @objective(model, Min,
        (1/L) * sum(F(x[l,:,:], scenarios[l]) for l=1:L)
    )
end

function saa_objective_depth_1(u,scenarios,F,T,qs,model)
    #Objective
    L = length(scenarios)

    @expression(model, x[l=1:L, t=1:T, i=1:qs[t]],
    sum(u[t, i, s, s > 1 ? scenarios[l][s-1] : 1] for s=1:t))

    @objective(model, Min,
        (1/L) * sum(F(x[l,:,:], scenarios[l]) for l=1:L)
    )
end

function linear_betas(c,disturbances,depth)
    T = length(c)
    n_scenarios = [[1 for i=1:depth]; [length(scenario) for scenario in disturbances]]
    n_betas = [[prod(n_scenarios[tau:tau+depth-1]) for tau=1:t] for t=1:T]

    betas = [ [ repeat(c[t][tau],n_betas[t][tau]) for tau = 1:t ] for t = 1:T ]

    for t=2:T, tau=2:t, d=1:n_betas[t][tau]
        betas[t][tau][d,:] *= disturbances[tau-1][(d-1) % n_scenarios[tau+depth-1] + 1] 
    end
    
    return betas
end