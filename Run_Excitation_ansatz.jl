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




	stop_site = 2

	println("Calculation started")


	Right_env_tensors = Creat_right_env(M, H, N, stop_site)



	Left_env_tensors = Creat_left_env(M, H, N, stop_site)


	B_approx = Approx_B_tensor(Right_env_tensors, Left_env_tensors, H, M, N, stop_site)


	New_tensor = ITensor()




	New_tensor = Approx_B_tensor(Right_env_tensors, Left_env_tensors, H, M, N, stop_site)

	val = dag(New_tensor) * New_tensor
	@show inds(New_tensor)
	@show val

	stop_site = 1

	println("Calculation started")


	Right_env_tensors = Creat_right_env(M, H, N, stop_site)



	Left_env_tensors = Creat_left_env(M, H, N, stop_site)

	New_tensor = ITensor()
	New_tensor = Approx_B_tensor(Right_env_tensors, Left_env_tensors, H, M, N, 1)

	val = dag(New_tensor) * New_tensor
	@show inds(New_tensor)
	@show val
	

	stop_site = N

	println("Calculation started")


	Right_env_tensors = Creat_right_env(M, H, N, stop_site)
	@show stop_site
	@show inds(Right_env_tensors[1])
	@show inds(Right_env_tensors[2])
	@show inds(Right_env_tensors[3])

	stop_site = N - 1

	println("Calculation started")


	Right_env_tensors = Creat_right_env(M, H, N, stop_site)
	@show stop_site
	@show inds(Right_env_tensors[1])
	@show inds(Right_env_tensors[2])
	@show inds(Right_env_tensors[3])


	stop_site = N - 2

	println("Calculation started")


	Right_env_tensors = Creat_right_env(M, H, N, stop_site)
	@show stop_site
	@show inds(Right_env_tensors[1])
	@show inds(Right_env_tensors[2])
	@show inds(Right_env_tensors[3])

	stop_site = N - 3

	println("Calculation started")


	Right_env_tensors = Creat_right_env(M, H, N, stop_site)
	@show stop_site
	@show inds(Right_env_tensors[1])
	@show inds(Right_env_tensors[2])
	@show inds(Right_env_tensors[3])
	println("\n\n\n")

	stop_site = 1

	println("Calculation started")


	Left_env_tensors = Creat_left_env(M, H, N, stop_site)
	@show stop_site
	@show inds(Left_env_tensors[1])
	@show inds(Left_env_tensors[2])
	@show inds(Left_env_tensors[3])


	stop_site = 2

	println("Calculation started")


	Left_env_tensors = Creat_left_env(M, H, N, stop_site)
	@show stop_site
	@show inds(Left_env_tensors[1])
	@show inds(Left_env_tensors[2])
	@show inds(Left_env_tensors[3])

	stop_site = 3

	println("Calculation started")


	Left_env_tensors = Creat_left_env(M, H, N, stop_site)

	@show stop_site
	@show inds(Left_env_tensors[1])
	@show inds(Left_env_tensors[2])
	@show inds(Left_env_tensors[3])

	stop_site = 4

	println("Calculation started")


	Left_env_tensors = Creat_left_env(M, H, N, stop_site)
	@show stop_site
	@show inds(Left_env_tensors[1])
	@show inds(Left_env_tensors[2])
	@show inds(Left_env_tensors[3])


	println("\n\n\n")


	@show inds(M[2, 1])
	@show inds(M[2, 2])
	@show inds(M[2, 3])




	return nothing



end

main()
