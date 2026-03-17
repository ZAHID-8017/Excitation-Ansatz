function Left_Null_space(psi::MPS, M::Matrix{ITensor}, i::Int)::Tuple{ITensor, Index}




	tot_size = length(psi)

	psi0 = deepcopy(psi)

	psi0 = dag(psi0)

	sites = siteinds(psi0)

	if i < tot_size


		s1 = sites[i]
		l1 = linkind(psi0, i - 1)
		l2 = linkind(psi0, i)
		New_M = dag(M[i, 2])


		if isnothing(l1)


			New_M = dag(M[i, 2])


			N = nullspace(New_M, l2)
			n = uniqueindex(N, New_M)


			return N, n

		else


			C = combiner(s1, l1)
			New_M = dag(M[i, 2]) * C
			N = nullspace(New_M, l2)


			n = uniqueindex(N, New_M)

			N = dag(C) * N


			return N, n

		end


	else

		s1 = sites[i]
		l1 = linkind(psi0, i - 1)
		l2 = linkind(psi0, i)


		U, S, V = svd(dag(M[i, 3]), s1, l1)
		left_ind = commonind(U, S)

		New_M = U

		N = nullspace(New_M, left_ind)

		n = uniqueindex(N, New_M)


		return N, n


	end

end