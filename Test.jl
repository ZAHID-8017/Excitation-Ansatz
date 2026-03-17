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

	for i in 1:200


		M = Run_excitation_ansatz(H, M, V_Null, Nsite)
		#=

		Trial_M = Vector{ITensor}(undef, Nsite)
		val = 0

		for stop_site in 1:Nsite


			Left_env_tensors = Creat_left_env(M, H, Nsite, stop_site)
			Right_env_tensors = Creat_right_env(M, H, Nsite, stop_site)


			B_approx = Approx_B_tensor(Right_env_tensors, Left_env_tensors, H, M, Nsite, stop_site)
			B_approx = noprime!(B_approx)




			B_approx = V_Null[stop_site] * (dag(V_Null[stop_site]) * B_approx)

			Trial_M[stop_site] = B_approx




			val += scalar(dag(B_approx) * B_approx)

			@show scalar(dag(B_approx) * B_approx)





		end



		for stop_site in 1:Nsite
			M[stop_site, 3] = Trial_M[stop_site] / val^(1/2)

		end

		Trial_M = []
		=#

	end

	val = 0
	for site in 1:Nsite
		val += scalar(dag(M[site, 3]) * M[site, 3])
	end

	for site in 1:Nsite
		M[site, 3] = M[site, 3] / val^(1/2)
	end



	Temp_MPS = Create_MPS(psi0, M, 1)

	for i in 2:Nsite
		Temp_MPS += Create_MPS(psi0, M, i)
	end

	@show inner(H, Temp_MPS, H, Temp_MPS)


	@show prime(dag(M[2, 3]), commonind(M[2, 3], M[3, 1])) * M[2, 2]

	@show expect(Temp_MPS, "Sz")
	@show inner(Temp_MPS, psi0)


	@show inner(Temp_MPS', H, Temp_MPS) - inner(psi', H, psi)

	#=

	println("Compute the following quantity\n")

	Sweep = 5
	m = 3

	α, β, v = lanczos_for_excitation_ansatz(H, Temp_MPS, psi0, M, V_Null, Nsite, m)

	@show α
	@show β
	T = Tridiagonal(β[1:(end-1)], α, β[1:(end-1)])

	println("Approximate eigenvalues = ", eigvals(Matrix(T)))

	println("Approximate eigenvalues = ", eigvals(Matrix(T))[1] - inner(psi', H, psi))
	=#












	return nothing
end

main()



