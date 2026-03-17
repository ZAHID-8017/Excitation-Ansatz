using ITensors, ITensorMPS
using JSON3
using HDF5

include("Create_env.jl")




function main()







	########################################################################
	f = h5open("Final_MPS_spin1.h5", "r")
	psi0 = read(f, "psi", MPS)
	close(f)

	sites = siteinds(psi0)

	N = length(sites)

	os = OpSum()
	for j ∈ 1:(N-1)
		os += "Sz", j, "Sz", j+1
		os += 1/2, "S+", j, "S-", j+1
		os += 1/2, "S-", j, "S+", j+1
	end
	H = MPO(os, sites)


	println(orthocenter(psi0))

	########################################################################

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


	#=
	@show M[N - 1, 1]
	@show M[N - 1, 2]
	@show M[N - 1, 3]


	A1 = M[N-1, 2] * M[N, 3]  
	A2 = M[N-1, 3] * M[N, 1]
	@show A1
	@show A2
	=#



	# Create a Right enviornment

	stop_site = 10
	#step = 1
	#=


	Right_env_tensors = Vector{ITensor}()
	push!(Right_env_tensors, Empty)
	push!(Right_env_tensors, Empty)
	push!(Right_env_tensors, Empty)

	A1 = prime(dag(M[N, 1])) * H[N] * M[N, 1]

	A3 = prime(dag(M[N, 3])) * H[N] * M[N, 1]

	Right_env_tensors[1] = A1
	Right_env_tensors[3] = A3
	@show Right_env_tensors[1]
	#@show Right_env_tensors[3]







	#step = 2

	A1 = Right_env_tensors[1]
	A3 = Right_env_tensors[3]



	A11 = prime(dag(M[N-1, 1])) * H[N-1] * A1 * M[N-1, 1]

	A23 = prime(dag(M[N-1, 2])) * H[N-1] * A3 * M[N-1, 1]

	A31 = prime(dag(M[N-1, 3])) * H[N-1] * A1 * M[N-1, 1]




	Right_env_tensors[1] = A11
	Right_env_tensors[2] = A23
	Right_env_tensors[3] = A31


	@show A11
	#@show A12
	#@show A13




	#step = 3


	A1 = Right_env_tensors[1]
	A2 = Right_env_tensors[2]
	A3 = Right_env_tensors[3]


	A11 = prime(dag(M[N-1, 1])) * H[N-1] * A1 * M[N-1, 1]

	A23 = prime(dag(M[N-1, 2])) * H[N-1] * A3 * M[N-1, 1]

	A31 = prime(dag(M[N-1, 3])) * H[N-1] * A1 * M[N-1, 1]

	A22 = prime(dag(M[N-2, 2])) * H[N-2] * A2 * M[N-2, 1]


	@show A15 = A22 + A23

	Right_env_tensors[1] = A11
	Right_env_tensors[2] = A22 + A23
	Right_env_tensors[3] = A31
	#####################################################################################################################
	######################################################################################################################


	#create a left enviornment



	Left_env_tensors = Vector{ITensor}()
	push!(Left_env_tensors, Empty)
	push!(Left_env_tensors, Empty)
	push!(Left_env_tensors, Empty)

	A2 = prime(dag(M[1, 2])) * H[1] * M[1, 2]

	A3 = prime(dag(M[1, 3])) * H[1] * M[1, 2]

	Left_env_tensors[2] = A2
	Left_env_tensors[3] = A3
	@show Left_env_tensors[2]
	@show Left_env_tensors[3]






	#step = 2

	A2 = Left_env_tensors[2]
	A3 = Left_env_tensors[3]



	A22 = prime(dag(M[2, 2])) * H[2] * A2 * M[2, 2]

	A13 = prime(dag(M[2, 1])) * H[2] * A3 * M[2, 2]

	A32 = prime(dag(M[2, 3])) * H[2] * A2 * M[2, 2]




	Left_env_tensors[1] = A13
	Left_env_tensors[2] = A22
	Left_env_tensors[3] = A32


	@show A11
	#@show A12
	#@show A13




	#step = 3


	A1 = Left_env_tensors[1]
	A2 = Left_env_tensors[2]
	A3 = Left_env_tensors[3]


	A22 = prime(dag(M[3, 2])) * H[3] * A2 * M[3, 2]

	A13 = prime(dag(M[3, 1])) * H[3] * A3 * M[3, 2]

	A32 = prime(dag(M[3, 3])) * H[3] * A2 * M[3, 2]



	A11 = prime(dag(M[3, 1])) * H[3] * A1 * M[3, 2]


	Left_env_tensors[1] = A11 + A13
	Left_env_tensors[2] = A22
	Left_env_tensors[3] = A32

	=#

	println("Calculation started")
	#=
	Right_env_tensors = Creat_right_env(M, H, N, 10)



	#a = Right_env_tensors[1] + Right_env_tensors[2]
	#@show Right_env_tensors[1]
	a = inds(Right_env_tensors[1])
	@show dir(Right_env_tensors[1], a[1])
	=#

	Left_env_tensors = Creat_right_env(M, H, N, N-1)

	@show Left_env_tensors[1]
	@show Left_env_tensors[2]
	@show Left_env_tensors[3]




	
















	return nothing



end

main()
