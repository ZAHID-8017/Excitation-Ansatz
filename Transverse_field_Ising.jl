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
	N = 16

	sites = siteinds("S=1/2", N)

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




	#
	# Make sure to do lots of sweeps
	# when finding excited states
	#
	maxdim1 = [10, 20, 40, 80]



	# Calculate the length of the new array
	maxdim_length = length(maxdim1) * 6

	# Initialize an uninitialized array of type Integer with the calculated length
	maxdim = Array{Int}(undef, maxdim_length)

	# Fill the array using a for loop
	index = 1
	for element in maxdim1
		for _ in 1:6
			maxdim[index] = element
			index += 1
		end
	end

	index = 1


	@show maxdim
	nsweeps = length(maxdim)
	cutoff = [1E-8]
	noise = [1E-6]

	#
	# Compute the ground state psi0
	#
	psi0_init = random_mps(sites; linkdims = 2)
	energy0, psi0 = dmrg(H, psi0_init; nsweeps, maxdim, cutoff)

	f = h5open("Final_MPS_spin1.h5", "w")
	write(f, "psi", psi0)
	close(f)

	println()

	#
	# Compute the first excited state psi1
	#
	psi1_init = random_mps(sites; linkdims = 2)
	energy1, psi1 = dmrg(H, [psi0], psi1_init; nsweeps, maxdim, cutoff, weight)

	# Check psi1 is orthogonal to psi0
	@show inner(psi1, psi0)


	#
	# The expected gap of the transverse field Ising
	# model is given by Eg = 2*|h-1|
	#
	# (The DMRG gap will have finite-size corrections)
	#
	println("DMRG energy gap = ", energy1-energy0);
	println("Theoretical gap = ", 2*abs(h-1));

	println()

	#
	# Compute the second excited state psi2
	#
	psi2_init = random_mps(sites; linkdims = 2)
	energy2, psi2 = dmrg(H, [psi0, psi1], psi2_init; nsweeps, maxdim, cutoff, weight)

	# Check psi2 is orthogonal to psi0 and psi1
	@show inner(psi2, psi0)
	@show inner(psi2, psi1)

	psi3_init = random_mps(sites; linkdims = 2)
	energy3, psi3 = dmrg(H, [psi0, psi1, psi2], psi3_init; nsweeps, maxdim, cutoff, weight)

	@show inner(psi2, psi0)
	@show inner(psi2, psi1)


	psi4_init = random_mps(sites; linkdims = 2)
	energy4, psi4 = dmrg(H, [psi0, psi1, psi2, psi3], psi4_init; nsweeps, maxdim, cutoff, weight)
	@show inner(psi2, psi0)
	@show inner(psi2, psi1)


	psi5_init = random_mps(sites; linkdims = 2)
	energy5, psi5 = dmrg(H, [psi0, psi1, psi2, psi3, psi4], psi5_init; nsweeps, maxdim, cutoff, weight)

	@show inner(psi2, psi0)
	@show inner(psi2, psi1)

	psi6_init = random_mps(sites; linkdims = 2)
	energy6, psi6 = dmrg(H, [psi0, psi1, psi2, psi3, psi4, psi5], psi6_init; nsweeps, maxdim, cutoff, weight)
	@show inner(psi2, psi0)
	@show inner(psi2, psi1)

	return nothing
end

main()



