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


	#=

	sites = siteinds(psi)


	N = length(sites)

	os = OpSum()
	for j ∈ 1:(N-1)
		os += "Sz", j, "Sz", j+1
		os += 1/2, "S+", j, "S-", j+1
		os += 1/2, "S-", j, "S+", j+1
	end
	H = MPO(os, sites)
	=#



	h = 2.0

	weight = 20*h # use a large weight
	# since gap is expected to be large


	#
	# Use the OpSum feature to create the
	# transverse field Ising model
	#
	# Factors of 4 and 2 are to rescale
	# spin operators into Pauli matrices
	#
	os = OpSum()
	for j ∈ 1:(N-1)
		os -= 4, "Sz", j, "Sz", j+1
	end
	os -= 4, "Sz", 1, "Sz", N
	for j ∈ 1:N
		os -= 2*h, "Sx", j;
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


	println(typeof(M))




	m = 6
	α, β, Krylov_vectors = lanczos_for_excitation_ansatz(H, M, V_Null, psi0, Nsite, m)
	@show α
	@show β

	# Build tridiagonal matrix T
	T = Tridiagonal(β[1:(end-1)], α, β[1:(end-1)])
	Eigen = eigen(T)

	println("Approximate eigenvalues = ", Eigen.values[1:6])

	vi = Eigen.vectors[:, 3]


	println(vi[3])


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

	MPS_Eigen_vector = vi[1] * Krylov_vectors[1]

	for i in 2:5
		println((vi[i]))
		MPS_Eigen_vector = MPS_Eigen_vector + vi[i] * Krylov_vectors[i]
	end


	@show siteinds(MPS_Eigen_vector)

	sites = siteinds(MPS_Eigen_vector)

	MPS_Eigen_vector_copy = deepcopy(MPS_Eigen_vector)
	@show siteinds(MPS_Eigen_vector_copy)

	MPS_Eigen_vector_copy[N] = MPS_Eigen_vector_copy[N] * delta(sites[N], prime(sites[1]))

	for i in 1:5
		MPS_Eigen_vector_copy[i] = MPS_Eigen_vector_copy[i] * delta(sites[i], prime(sites[i+1]))
	end



	@show siteinds(MPS_Eigen_vector_copy)

	@show dot(MPS_Eigen_vector_copy, MPS_Eigen_vector')



	@show inds(MPS_Eigen_vector_copy[1] * MPS_Eigen_vector[2]' * MPS_Eigen_vector_copy[2])





	return nothing
end

main()



