using ITensors, ITensorMPS
using JSON3
using HDF5


function Creat_M_matrix(psi::MPS)::Matrix{ITensor}

	psi0 = deepcopy(psi)

	N = length(psi0)

	Empty = ITensor()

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

	return M

end





function Left_Null_space(psi::MPS, M::Matrix{ITensor}, i::Int)::Tuple{ITensor, Index}



	tot_size = length(psi)


	sites = siteinds(psi)


	if i < tot_size - 1


		s1 = sites[i]

		l2 = commonind(M[i, 2], M[i+1, 2])

		New_M = dag(M[i, 2])

		N = nullspace(New_M, l2)
		n = uniqueindex(N, New_M)







		return N, n


	elseif i == tot_size - 1

		s1 = sites[i]

		l2 = commonind(M[i, 2], M[i+1, 3])

		New_M = dag(M[i, 2])

		N = nullspace(New_M, l2)
		n = uniqueindex(N, New_M)







		return N, n



	else


		s1 = sites[i]
		l1 = commonind(M[i-1, 2], M[i, 3])



		U, S, V = svd(dag(M[i, 3]), s1, l1)
		left_ind = commonind(U, S)

		New_M = U

		N = nullspace(New_M, left_ind)

		n = uniqueindex(N, New_M)


		return N, n


	end


end

function Create_Parametrized_B!(psi::MPS, M::Matrix{ITensor})::Matrix{ITensor}

	psi0 = deepcopy(psi)
	Nsite = length(psi0)
	M = deepcopy(M)
	for i in 1:Nsite


		if i < Nsite


			N, n = Left_Null_space(psi0, M, i)


			l2 = commonind(M[i, 3], M[i+1, 1])

			A = random_itensor(n, l2)


			B = N * A

			M[i, 3] = B

		else
			N, n = Left_Null_space(psi0, M, i)



			A = random_itensor(n)


			B = N * A

			M[i, 3] = B
		end

	end

	val = 0
	for i in 1:Nsite
		val += scalar(dag(M[i, 3]) * M[i, 3])
	end

	for i in 1:Nsite
		M[i, 3] = M[i, 3] / val^(1/2)
	end

	val = 0


	return M


end


function Create_V_Null(psi::MPS, M::Matrix{ITensor})::Vector{ITensor}

	psi0 = deepcopy(psi)
	Nsite = length(psi0)
	V_Null = Vector{ITensor}(undef, Nsite)
	for i in 1:Nsite
		N, n = Left_Null_space(psi0, M, i)
		V_Null[i] = N
	end

	return V_Null
end




function Creat_right_env(M::Matrix{ITensor}, H::MPO, N::Int, stop_site::Int)::Vector{ITensor}


	Empty = ITensor()
	Right_env_tensors = Vector{ITensor}()
	push!(Right_env_tensors, Empty)
	push!(Right_env_tensors, Empty)
	push!(Right_env_tensors, Empty)
	if stop_site == N
		return Right_env_tensors
	end

	#####################################################################################################################
	######################################################################################################################

	#step 1

	A1 = prime(dag(M[N, 1])) * H[N] * M[N, 1]

	A3 = prime(dag(M[N, 1])) * H[N] * M[N, 3]

	Right_env_tensors[1] = A1
	Right_env_tensors[3] = A3

	if stop_site == N - 1
		return Right_env_tensors
	end



	#####################################################################################################################
	######################################################################################################################






	#step = 2

	A1 = Right_env_tensors[1]
	A3 = Right_env_tensors[3]



	A11 = prime(dag(M[N-1, 1])) * H[N-1] * A1 * M[N-1, 1]

	A23 = prime(dag(M[N-1, 1])) * H[N-1] * A3 * M[N-1, 2]

	A31 = prime(dag(M[N-1, 1])) * H[N-1] * A1 * M[N-1, 3]




	Right_env_tensors[1] = A11
	Right_env_tensors[2] = A23
	Right_env_tensors[3] = A31

	if stop_site == N - 2
		return Right_env_tensors
	end

	#####################################################################################################################
	######################################################################################################################

	#step = 3


	A1 = Right_env_tensors[1]
	A2 = Right_env_tensors[2]
	A3 = Right_env_tensors[3]


	A11 = prime(dag(M[N-2, 1])) * H[N-2] * A1 * M[N-2, 1]

	A23 = prime(dag(M[N-2, 1])) * H[N-2] * A3 * M[N-2, 2]

	A31 = prime(dag(M[N-2, 1])) * H[N-2] * A1 * M[N-2, 3]

	A22 = prime(dag(M[N-2, 1])) * H[N-2] * A2 * M[N-2, 2]



	Right_env_tensors[1] = A11
	Right_env_tensors[2] = A22 + A23
	Right_env_tensors[3] = A31

	if stop_site == N - 3
		return Right_env_tensors
	end
	#####################################################################################################################
	######################################################################################################################


	current_site = N - 3
	inc = -1

	while current_site > stop_site


		A1 = Right_env_tensors[1]
		A2 = Right_env_tensors[2]
		A3 = Right_env_tensors[3]


		A11 = prime(dag(M[current_site, 1])) * H[current_site] * A1 * M[current_site, 1]

		A23 = prime(dag(M[current_site, 1])) * H[current_site] * A3 * M[current_site, 2]

		A31 = prime(dag(M[current_site, 1])) * H[current_site] * A1 * M[current_site, 3]

		A22 = prime(dag(M[current_site, 1])) * H[current_site] * A2 * M[current_site, 2]



		Right_env_tensors[1] = A11
		Right_env_tensors[2] = A22 + A23
		Right_env_tensors[3] = A31

		current_site = current_site + inc





	end





	return Right_env_tensors




end

function Creat_left_env(M::Matrix{ITensor}, H::MPO, N::Int, stop_site::Int)::Vector{ITensor}

	Empty = ITensor()

	Left_env_tensors = Vector{ITensor}()
	push!(Left_env_tensors, Empty)
	push!(Left_env_tensors, Empty)
	push!(Left_env_tensors, Empty)

	if stop_site == 1
		return Left_env_tensors
	end

	#####################################################################################################################
	######################################################################################################################



	A2 = prime(dag(M[1, 2])) * H[1] * M[1, 2]

	A3 = prime(dag(M[1, 2])) * H[1] * M[1, 3]

	Left_env_tensors[2] = A2
	Left_env_tensors[3] = A3

	if stop_site == 2

		return Left_env_tensors
	end




	#####################################################################################################################
	######################################################################################################################





	#step = 2

	A2 = Left_env_tensors[2]
	A3 = Left_env_tensors[3]



	A22 = prime(dag(M[2, 2])) * H[2] * A2 * M[2, 2]

	A13 = prime(dag(M[2, 2])) * H[2] * A3 * M[2, 1]

	A32 = prime(dag(M[2, 2])) * H[2] * A2 * M[2, 3]




	Left_env_tensors[1] = A13
	Left_env_tensors[2] = A22
	Left_env_tensors[3] = A32

	if stop_site == 3
		return Left_env_tensors
	end

	#####################################################################################################################
	######################################################################################################################




	#step = 3


	A1 = Left_env_tensors[1]
	A2 = Left_env_tensors[2]
	A3 = Left_env_tensors[3]


	A22 = prime(dag(M[3, 2])) * H[3] * A2 * M[3, 2]

	A13 = prime(dag(M[3, 2])) * H[3] * A3 * M[3, 1]

	A32 = prime(dag(M[3, 2])) * H[3] * A2 * M[3, 3]



	A11 = prime(dag(M[3, 2])) * H[3] * A1 * M[3, 1]



	Left_env_tensors[1] = A11 + A13
	Left_env_tensors[2] = A22
	Left_env_tensors[3] = A32


	if stop_site == 4
		return Left_env_tensors
	end
	#####################################################################################################################
	######################################################################################################################



	current_site = 4
	inc = 1

	while current_site < stop_site


		A1 = Left_env_tensors[1]
		A2 = Left_env_tensors[2]
		A3 = Left_env_tensors[3]


		A22 = prime(dag(M[current_site, 2])) * H[current_site] * A2 * M[current_site, 2]

		A13 = prime(dag(M[current_site, 2])) * H[current_site] * A3 * M[current_site, 1]

		A32 = prime(dag(M[current_site, 2])) * H[current_site] * A2 * M[current_site, 3]



		A11 = prime(dag(M[current_site, 2])) * H[current_site] * A1 * M[current_site, 1]


		Left_env_tensors[1] = A11 + A13
		Left_env_tensors[2] = A22
		Left_env_tensors[3] = A32

		current_site = current_site + inc





	end






	return Left_env_tensors




end

function Approx_B_tensor(Right_env_tensors::Vector{ITensor}, Left_env_tensors::Vector{ITensor}, H::MPO, M::Matrix{ITensor}, End_site::Int, stop_site::Int)::ITensor


	New_tensor = ITensor()

	if stop_site == 1


		New_tensor += M[stop_site, 2] * H[stop_site] * Right_env_tensors[3]
		New_tensor += M[stop_site, 2] * H[stop_site] * Right_env_tensors[2]



		New_tensor += M[stop_site, 3] * H[stop_site] * Right_env_tensors[1]

		return New_tensor


	elseif stop_site == 2


		New_tensor += Left_env_tensors[3] * M[stop_site, 1] * H[stop_site] * Right_env_tensors[1]


		New_tensor += Left_env_tensors[2] * M[stop_site, 2] * H[stop_site] * Right_env_tensors[3]
		New_tensor += Left_env_tensors[2] * M[stop_site, 2] * H[stop_site] * Right_env_tensors[2]



		New_tensor += Left_env_tensors[2] * M[stop_site, 3] * H[stop_site] * Right_env_tensors[1]

		return New_tensor



	elseif stop_site == End_site - 1


		New_tensor += Left_env_tensors[3] * M[stop_site, 1] * H[stop_site] * Right_env_tensors[1]
		New_tensor += Left_env_tensors[1] * M[stop_site, 1] * H[stop_site] * Right_env_tensors[1]


		New_tensor += Left_env_tensors[2] * M[stop_site, 2] * H[stop_site] * Right_env_tensors[3]




		New_tensor += Left_env_tensors[2] * M[stop_site, 3] * H[stop_site] * Right_env_tensors[1]

		return New_tensor

	elseif stop_site == End_site


		New_tensor += Left_env_tensors[3] * M[stop_site, 1] * H[stop_site]
		New_tensor += Left_env_tensors[1] * M[stop_site, 1] * H[stop_site]




		New_tensor += Left_env_tensors[2] * H[stop_site] * M[stop_site, 3]

		return New_tensor

	else

		New_tensor += Left_env_tensors[3] * M[stop_site, 1] * H[stop_site] * Right_env_tensors[1]
		New_tensor += Left_env_tensors[1] * M[stop_site, 1] * H[stop_site] * Right_env_tensors[1]


		New_tensor += Left_env_tensors[2] * M[stop_site, 2] * H[stop_site] * Right_env_tensors[3]
		New_tensor += Left_env_tensors[2] * M[stop_site, 2] * H[stop_site] * Right_env_tensors[2]



		New_tensor += Left_env_tensors[2] * M[stop_site, 3] * H[stop_site] * Right_env_tensors[1]

		return New_tensor

	end





end



function Create_MPS(psi::MPS, M::Matrix{ITensor}, Ortho_center::Int)::MPS
	psi0 = deepcopy(psi)
	Nsite = length(psi0)


	if Ortho_center == 1
		psi0[Ortho_center] = M[Ortho_center, 3]
		current_site = Nsite
		inc = -1
		while current_site > Ortho_center
			psi0[current_site] = M[current_site, 1]
			current_site += inc
		end

		return psi0


	elseif Ortho_center > 1 && Ortho_center < Nsite
		psi0[Ortho_center] = M[Ortho_center, 3]
		current_site = Nsite
		inc = -1
		while current_site > Ortho_center
			psi0[current_site] = M[current_site, 1]
			current_site += inc
		end

		current_site = 1
		inc = 1
		while current_site < Ortho_center
			psi0[current_site] = M[current_site, 2]
			current_site += inc
		end



		return psi0


	else
		psi0[Ortho_center] = M[Ortho_center, 3]
		current_site = 1
		inc = 1
		while current_site < Ortho_center
			psi0[current_site] = M[current_site, 2]
			current_site += inc
		end

		return psi0
	end
end

function Create_quasiparticle_MPS(psi::MPS, M::Matrix{ITensor})::MPS


	Nsite = length(psi)
	psi0 = deepcopy(psi)

	Temp_MPS = MPS()
	Temp_MPS = Create_MPS(psi0, M, 1)

	for i in 2:Nsite
		Temp_MPS += Create_MPS(psi0, M, i)
	end

	return Temp_MPS

end


function Run_excitation_ansatz(H::MPO, M::Matrix{ITensor}, V_Null::Vector{ITensor}, Nsite::Int)



	M_new = deepcopy(M)

	val = 0
	for site in 1:Nsite
		val += scalar(dag(M_new[site, 3]) * M_new[site, 3])
	end

	for site in 1:Nsite
		M_new[site, 3] = M_new[site, 3] / val^(1/2)
	end




	Trial_M = Vector{ITensor}(undef, Nsite)
	val = 0


	for stop_site in 1:Nsite

		Left_env_tensors = Creat_left_env(M_new, H, Nsite, stop_site)
		Right_env_tensors = Creat_right_env(M_new, H, Nsite, stop_site)

		B_approx = Approx_B_tensor(Right_env_tensors, Left_env_tensors, H, M_new, Nsite, stop_site)
		B_approx = noprime!(B_approx)

		B_approx = V_Null[stop_site] * (dag(V_Null[stop_site]) * B_approx)


		Trial_M[stop_site] = B_approx



	end


	for site in 1:Nsite
		M_new[site, 3] = Trial_M[site]
	end






	Trial_M = []


	return M_new

end










function lanczos_for_excitation_ansatz(H::MPO, M::Matrix{ITensor}, V_Null::Vector{ITensor}, psi0::MPS, Nsite::Int, m::Int)


	α = zeros(m)
	β = zeros(m)

	Krylov_vectors = []

	########################################################################
	########################################################################
	# Step 1 construct v1
	val = 0
	for site in 1:Nsite
		val += scalar(dag(M[site, 3]) * M[site, 3])
	end
	@show val
	for site in 1:Nsite
		M[site, 3] = M[site, 3] / val^(1/2)
	end


	M_v1 = deepcopy(M)

	v1 = Create_quasiparticle_MPS(psi0, M_v1)




	push!(Krylov_vectors, v1)

	@show inner(v1, v1)
	########################################################################
	########################################################################
	# Step 2 construct w1_p

	M_Av1 = Run_excitation_ansatz(H, M_v1, V_Null, Nsite)
	M_w1_p = deepcopy(M_Av1) #Add deepcopy here 

	w1_p = Create_quasiparticle_MPS(psi0, M_w1_p)


	@show inner(w1_p, w1_p)
	########################################################################
	########################################################################

	# Step 3 construct alpha1
	α[1] = inner(v1, w1_p)

	@show α[1]

	########################################################################
	########################################################################

	# Step 4 construct w1
	M_w1 = Matrix{ITensor}(undef, Nsite, 3)

	for k in 1:Nsite

		M_w1[k, 1] = M_w1_p[k, 1]
		M_w1[k, 2] = M_w1_p[k, 2]
		M_w1[k, 3] = M_w1_p[k, 3] - α[1] * M_v1[k, 3]
	end

	w1 = Create_quasiparticle_MPS(psi0, M_w1)

	@show inner(w1, w1)
	########################################################################
	########################################################################

	M_wj_minus_1 = deepcopy(M_w1)
	M_vj_minus_1 = deepcopy(M_v1)

	wj_minus_1 = deepcopy(w1)
	vj_minus_1 = deepcopy(v1)

	M_vj = Matrix{ITensor}(undef, Nsite, 3)
	M_wj_p = Matrix{ITensor}(undef, Nsite, 3)
	M_wj = Matrix{ITensor}(undef, Nsite, 3)

	for j in 2:m



		########################################################################
		########################################################################

		β[j-1] = inner(wj_minus_1, wj_minus_1)^(0.5)



		if β[j-1] == 0
			println("Converged early at iteration $j")
			return α[1:(j-1)], β[1:(j-1)], v[:, 1:(j-1)]
		end
		########################################################################
		########################################################################


		for k in 1:Nsite

			M_vj[k, 1] = M_wj_minus_1[k, 1]
			M_vj[k, 2] = M_wj_minus_1[k, 2]
			M_vj[k, 3] = M_wj_minus_1[k, 3] / β[j-1]

		end
		########################################################################
		########################################################################


		# step 1 construct vj, and vj_minus_1
		vj = Create_quasiparticle_MPS(psi0, M_vj)
		vj_minus_1 = Create_quasiparticle_MPS(psi0, M_vj_minus_1)

		push!(Krylov_vectors, vj)
		########################################################################
		########################################################################

		#step 2  construct  wj_p
		M_Avj = Run_excitation_ansatz(H, M_vj, V_Null, Nsite)



		for k in 1:Nsite

			M_wj_p[k, 1] = M_Avj[k, 1]
			M_wj_p[k, 2] = M_Avj[k, 2]
			M_wj_p[k, 3] = M_Avj[k, 3] - β[j-1] * M_vj_minus_1[k, 3]
		end


		wj_p = Create_quasiparticle_MPS(psi0, M_wj_p)

		########################################################################
		########################################################################

		#step 3 construct alpha_j

		α[j] = inner(vj, wj_p)

		########################################################################
		########################################################################

		#step 4 construct wj




		for k in 1:Nsite

			M_wj[k, 1] = M_wj_p[k, 1]
			M_wj[k, 2] = M_wj_p[k, 2]
			M_wj[k, 3] = M_wj_p[k, 3] - α[j] * M_vj[k, 3]

		end


		wj = Create_quasiparticle_MPS(psi0, M_wj)

		########################################################################
		########################################################################

		#step 5 prepare for the next loop

		M_wj_minus_1 = deepcopy(M_wj)
		M_vj_minus_1 = deepcopy(M_vj)

		wj_minus_1 = deepcopy(wj)
		vj_minus_1 = deepcopy(vj)



	end



	return α, β, Krylov_vectors

end

