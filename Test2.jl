using ITensors, ITensorMPS
using HDF5
include("Create_env.jl")
using DelimitedFiles


function main()

	########################################################################
	f = h5open("Final_MPS_spin1.h5", "r")
	psi = read(f, "psi", MPS)
	close(f)

	sites = siteinds(psi)


	N = length(sites)

	os = OpSum()
	for j ∈ 1:(N-1)
		os += "Sz", j, "Sz", j+1
		os += 1/2, "S+", j, "S-", j+1
		os += 1/2, "S-", j, "S+", j+1
	end
	H = MPO(os, sites)
	########################################################################



	psi0 = deepcopy(psi)
	Nsite = length(psi0)
	@show inner(psi0', H, psi0)^(2) * 100
	M = Creat_M_matrix(psi0)

	@show orthoCenter(psi0)


	Temp_MPS = Create_MPS(psi0, M, 1)

	for i in 2:Nsite
		Temp_MPS += Create_MPS(psi0, M, i)
	end

	@show inner(H, Temp_MPS, H, Temp_MPS)





















	return nothing
end

main()



#=
using ITensors, ITensorMPS
using HDF5
include("Create_env.jl")
function Checkend(n, N)
	if n == 1 || n == N
		return true
	else
		return false
	end
end
function main()
	N = 6
	sites = siteinds("S=1", N)
	sites = siteinds(n->Checkend(n, N) ? "S=1/2" : "S=1", N)
	@show sites



	os = OpSum()
	#spinhaf to spin one 
	#=
	j = 1
	os += "Sz", j, "Sz", j+1
	os += 1/2, "S+", j, "S-", j+1
	os += 1/2, "S-", j, "S+", j+1


	#spinhaf to spin one 
	j = N-1
	os += "Sz", j, "Sz", j+1
	os += 1/2, "S+", j, "S-", j+1
	os += 1/2, "S-", j, "S+", j+1
	=#

	for j ∈ 1:(N-)
		os += "Sz", j, "Sz", j+1
		os += 1/2, "S+", j, "S-", j+1
		os += 1/2, "S-", j, "S+", j+1
	end

	=#