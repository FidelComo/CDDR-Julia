using CDDR

using JuMP
using Ipopt
using StatsBase

problem = CDDR_Model()

T = 3
problem.T = T

problem.subi_a = [[[] for tau=1:t] for t=1:T]
problem.subj_a = [[[] for tau=1:t] for t=1:T]
problem.valij_a = [[[] for tau=1:t] for t=1:T]

for t=1:T

    problem.subi_a[t][t]  = [1,1, 2, 2, 2,3,4,5, 6, 7, 8, 9]
    problem.subj_a[t][t]  = [1,2, 1, 3, 4,1,2,4, 1, 2, 3, 4]
    problem.valij_a[t][t] = [1,1,-1,-1,-1,1,1,1,-1,-1,-1,-1]

    if t > 1
        problem.subi_a[t][t-1]  = [1]
        problem.subj_a[t][t-1]  = [2]
        problem.valij_a[t][t-1] = [-1]
    end
end

c = [ [ zeros(1,9) for tau in 1:t ] for t in 1:T ]

c[1][1][1,:] = [0,-10,15,6,10,0,0,0,0] + [0.7,0.3,0,0,0,0,0,0,0]*4

c[2][1][1,:] = [0,-10,15,6,10,0,0,0,0] + [0.7,0.3,0,0,0,0,0,0,0]*2
c[2][2][1,:] = [0.7,0.3,0,0,0,0,0,0,0]

c[3][1][1,:] = [0,-10,15,6,10,0,0,0,0] + [0.7,0.3,0,0,0,0,0,0,0]
c[3][2][1,:] = [0.7,0.3,0,0,0,0,0,0,0]/2
c[3][3][1,:] = [0.7,0.3,0,0,0,0,0,0,0]

problem.ds = [1,2,2]
problem.ps = [9,9,9]
problem.qs = [4,4,4]

function F(x, scenario)
    scenario = [1; scenario]
    a = [[2], [4, 1], [3, 1]]
    sum(10*x[t,3] + a[t][scenario[t]]x[t,4]^2 for t=1:3)
end

probabilities = [0.5 0.5; 0.5 0.5]

L = 100
scenarios = [[sample([1,2],Weights(probabilities[i,:])) for i=1:T-1] for l=1:L]

for depth = 1:3
    problem.model = Model(Ipopt.Optimizer)
    problem.depth = depth
    problem.betas = linear_betas(c,[[2,6],[2,4]],depth)
    build!(problem)

    set_saa_objective!(problem,scenarios,F)

    set_silent(problem.model)
    optimize!(problem.model)

    println("Depth: ", depth)
    println("Number of variables: ", num_variables(problem.model))
    println("Number of constraints: ", num_constraints(problem.model; 
        count_variable_in_set_constraints=false))
    println("Termination status: ", termination_status(problem.model))
    println("Primal status: ", primal_status(problem.model))
    println("Objective value: ", objective_value(problem.model),"\n")
end