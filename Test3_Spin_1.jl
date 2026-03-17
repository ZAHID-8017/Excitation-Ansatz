using LinearAlgebra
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
	M = Creat_M_matrix(psi0)

	V_Null = Create_V_Null(psi0, M)
	M = Create_Parametrized_B!(psi0, M)
	########################################################################





	Temp_MPS = MPS()

	for i in 1:100


		M = Run_excitation_ansatz(H, M, V_Null, Nsite)


	end



	m = 10
	α, β = lanczos_for_excitation_ansatz(H, M, V_Null, psi0, Nsite, m)
	@show α
	@show β

	# Build tridiagonal matrix T
	T = Tridiagonal(β[1:(end-1)], α, β[1:(end-1)])
	V  = eigvals(T)
	println("Approximate eigenvalues = ", V)
	

	#=
	val = 0
	for site in 1:Nsite
		val += scalar(dag(M[site, 3]) * M[site, 3])
	end

	for site in 1:Nsite
		M[site, 3] = M[site, 3] / val^(1/2)
	end


	Temp_MPS = Create_quasiparticle_MPS(psi0, M)

	@show inner(Temp_MPS', H, Temp_MPS)
	=#






	return nothing
end

main()



