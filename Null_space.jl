using ITensors, ITensorMPS
using JSON3
using HDF5




function main()

	Nx = parse(Int, "4")
	Ny = parse(Int, "4")
	dt = parse(Float64, "0.0")
	U = parse(Float64, "12.0")
	t = parse(Float64, "1.0")
	println(Nx, "  ", Ny, "  ", dt, "  ", t, "   ", U)
	Seed = 1264798

	N = Nx * Ny







	########################################################################
	f = h5open("Final_MPS_spin1.h5", "r")
	psi0 = read(f, "psi", MPS)
	close(f)






	psi0 = orthogonalize!(psi0, 16)
	@show psi0[1]

	Val = inner(psi0, psi0)

	@show Val

	psi0 = dag(psi0)

	sites = siteinds(psi0)

	site_test = 5



	l1 = sites[site_test]

	l2 = dag(linkind(psi0, site_test - 1))

	l3 = linkind(psi0, site_test)

	@show l1
	@show l2
	@show l3

	L1 = combiner(l1, l2)

	psi02 = psi0[site_test] * L1



	N = nullspace(psi02, l3)


	n = uniqueindex(N, psi02)

	n1 = uniqueindex(N, psi02)

	N = nullspace(psi02, l3)


	n = uniqueindex(N, psi02)

	n1 = uniqueindex(N, psi02)




	@show n

	@show L1



	N = N * L1


	@show N

	U, S, V = svd(N, (l1, l2))
	@show U

	@show S

	@show V

	n = commonind(S, U)


	@show prime(dag(U), dag(n)) * U


	psi1 = deepcopy(dag(psi0))

	psi2 = deepcopy(dag(psi0))




	psi1 = orthogonalize!(psi1, site_test)



	l3 = linkind(psi1, site_test)

	@show l3



	T = delta(dag(n1), l3)

	@show T[dag(n1)=>65, l3=>64]

	A1 = U * S * V * T

	@show A1

	psi1[site_test] = A1



	Val = inner(psi2, psi1)

	@show Val

	Val = inner(psi1, psi1)

	@show Val

	Val = inner(psi2, psi2)

	@show Val

	Val = dag(U) * U

	@show Val[]


	A = U * S * V * T
	Val = dag(A) * A

	@show Val[]
	A = U
	V_T = dag(A) * psi2[site_test]

	@show V_T
	@show norm(V_T)












	#=


	#@show (prime(dag(N1), dag(n)) * N1)


	n = commonind(S, V)
	#@show (prime(dag(U), dag(n)) * U)

	#@show (dag(U) * psi0[site_test])

	#@show (prime(dag(psi0[2]), linkind(psi0, 2)) * psi0[2])

	T = randomITensor(dag(n), dag(l3))

	@show T
	@show S

	A1 = U * S * T

	@show A1



	f = h5open("Final_MPS.h5", "r")
	psi = read(f, "psi", MPS)
	close(f)

	psi = orthogonalize!(psi, site_test)

	@show psi[site_test]
	=#

	#=

	psi[site_test] = A1








	Val = inner(psi, psi0)

	@show Val

	Val = inner(psi, psi)

	@show Val

	Val = inner(psi0, psi0)

	@show Val




	A2 = S * T

	Val = dag(A2) * A2

	@show Val
	=#









	#@show (dag(U) * U)




















	return nothing



end

main()
