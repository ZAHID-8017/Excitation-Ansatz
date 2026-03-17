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
	N = 10
	#sites = siteinds("S=1", N)
	sites = siteinds(n->Checkend(n, N) ? "S=1/2" : "S=1", N)

	weight = 20
	os = OpSum()
	for j ∈ 1:(N-1)
		os += "Sz", j, "Sz", j+1
		os += 1/2, "S+", j, "S-", j+1
		os += 1/2, "S-", j, "S+", j+1
	end


	H = MPO(os, sites)

	psi0 = random_mps(sites; linkdims = 10)


	maxdim1 = [10, 20, 100, 200]



	# Calculate the length of the new array
	maxdim_length = length(maxdim1) * 4

	# Initialize an uninitialized array of type Integer with the calculated length
	maxdim = Array{Int}(undef, maxdim_length)

	# Fill the array using a for loop
	index = 1
	for element in maxdim1
		for _ in 1:4
			maxdim[index] = element
			index += 1
		end
	end

	index = 1


	@show maxdim
	nsweeps = length(maxdim)
	cutoff = [1E-8]
	noise = [1E-6]

	psi0_init = random_mps(sites; linkdims = 10)
	energy0, psi0 = dmrg(H, psi0_init; nsweeps, maxdim, cutoff, noise)



	println("********************\n\n")

	f = h5open("Final_MPS_spin1.h5", "w")
	write(f, "psi", psi0)
	close(f)

	#
	# Compute the first excited state psi1
	#
	psi1_init = random_mps(sites; linkdims = 10)
	energy1, psi1 = dmrg(H, [psi0], psi1_init; nsweeps, maxdim, cutoff, noise, weight)

	# Check psi1 is orthogonal to psi0
	@show inner(psi1, psi0)


	#
	# The expected gap of the transverse field Ising
	# model is given by Eg = 2*|h-1|
	#
	# (The DMRG gap will have finite-size corrections)
	#

	println()

	#
	# Compute the second excited state psi2
	#
	psi2_init = random_mps(sites; linkdims = 10)
	energy2, psi2 = dmrg(H, [psi0, psi1], psi2_init; nsweeps, maxdim, cutoff, noise, weight)

	# Check psi2 is orthogonal to psi0 and psi1
	@show inner(psi2, psi0)
	@show inner(psi2, psi1)

	psi3_init = random_mps(sites; linkdims = 10)
	energy3, psi3 = dmrg(H, [psi0, psi1, psi2], psi3_init; nsweeps, maxdim, cutoff, noise, weight)

	@show inner(psi2, psi0)
	@show inner(psi2, psi1)


	psi4_init = random_mps(sites; linkdims = 10)
	energy4, psi4 = dmrg(H, [psi0, psi1, psi2, psi3], psi4_init; nsweeps, maxdim, cutoff, noise, weight)
	@show inner(psi2, psi0)
	@show inner(psi2, psi1)


	psi5_init = random_mps(sites; linkdims = 10)
	energy5, psi5 = dmrg(H, [psi0, psi1, psi2, psi3, psi4], psi5_init; nsweeps, maxdim, cutoff, noise, weight)

	@show inner(psi2, psi0)
	@show inner(psi2, psi1)

	psi6_init = random_mps(sites; linkdims = 10)
	energy6, psi6 = dmrg(H, [psi0, psi1, psi2, psi3, psi4, psi5], psi6_init; nsweeps, maxdim, cutoff, noise, weight)
	@show inner(psi2, psi0)
	@show inner(psi2, psi1)


	#=


	psi0 = deepcopy(psi)




	Empty = ITensor()
	println(maxlinkdim(psi0))

	#@show (psi0[2])

	M = Matrix{ITensor}(undef, N, 3)



	#@show orthocenter(psi0)

	M[1, 1] = Empty
	M[1, 2] = Empty
	M[1, 3] = psi0[1]
	M[N, 1] = Empty
	M[N, 2] = Empty

	for i in 2:N
		M[i, 1] = psi0[i]
	end

	for i in 2:N

		psi0 = orthogonalize!(psi0, i)
		M[i-1, 2] = psi0[i-1]
		M[i, 3] = psi0[i]

	end

	site_test = 16

	@show inds(M[site_test, 1])


	site_test = 15

	@show inds(psi0[site_test])

	N, n = Null_space(psi0, M, site_test)




	@show inds(N)
	@show n

	@show inds(psi0[site_test])

	@show prime(dag(N), dag(n)) * M[site_test, 2]



	site_test = 16

	@show inds(M[site_test, 1])




	tot_size = 16
	i = 16
	psi0 = deepcopy(psi)

	@show orthocenter(psi0)
	psi0 = orthogonalize!(psi0, tot_size - 3)
	psi0 = dag(psi0)



	sites = siteinds(psi0)



	s1 = sites[i]
	l1 = linkind(psi0, i - 1)
	l2 = linkind(psi0, i)

	@show psi0[16]
	New_M = dag(M[i, 1])
	@show New_M


	@show s1
	@show l1
	@show l2

	@show inds(New_M)

	N = nullspace(New_M, l1)
	n = uniqueindex(N, New_M)

	@show N
	@show M[site_test, 1]



	@show inds(M[site_test, 1])

	@show prime(dag(N), dag(n)) * M[site_test, 1]


	@show inds(M[site_test, 1])
	=#






	return nothing
end

main()



