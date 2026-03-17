using LinearAlgebra
using ITensors, ITensorMPS
using HDF5
include("Create_env.jl")
using DelimitedFiles


function lanczos(A::AbstractMatrix, v0::AbstractVector, m::Int)
	n = size(A, 1)
	v = zeros(n, m)
	α = zeros(m)
	β = zeros(m)

	# Normalize initial vector
	v[:, 1] = v0 / norm(v0)
	w = A * v[:, 1]
	α[1] = dot(v[:, 1], w)
	w -= α[1] * v[:, 1]

	for j in 2:m
		β[j-1] = norm(w)
		if β[j-1] == 0
			println("Converged early at iteration $j")
			return α[1:(j-1)], β[1:(j-1)], v[:, 1:(j-1)]
		end

		v[:, j] = w / β[j-1]
		w = A * v[:, j] - β[j-1] * v[:, j-1]
		α[j] = dot(v[:, j], w)
		w -= α[j] * v[:, j]
	end

	return α, β, v
end


function main()
	# Example: Symmetric 5x5 matrix
	dim = 10
	A = randn(dim, dim)
	H = (A + A') / 2
	# make it Hermitian
	H = Diagonal(1:dim)






	v0 = ones(dim)
	


	@show v0

	@show v0
	@show norm(v0)
	m = 10

	α, β, V = lanczos(H, v0, m)
	@show β
	@show α


	# Build tridiagonal matrix T
	T = Tridiagonal(β[1:(end-1)], α, β[1:(end-1)])

	println(eigvals(T))
	#println("Approximate eigenvalues = ", eigvals(Matrix(T)))
	write_path = tempdir()

	@show write_path

	return nothing

end


main()
