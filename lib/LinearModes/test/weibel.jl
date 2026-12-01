# The Weibel relations and the Yee energy ratio checked in their own package; CrossCode's T-273
# and T-274 use them against Smilei, and EM's T-216 against a ParticleMesh run.

@testset "T-1463 the Weibel growth rates solve their dispersion relations; the Yee energy ratio [A5, WP-113]" begin
    for v0 in (0.05, 0.3, 0.9), ωp2 in (0.5, 1.0, 3.0), k in (0.01, 0.3, 1.0, 5.0, 100.0)
        γ0 = 1 / sqrt(1 - v0^2)
        g = weibel_cold_growth(k, v0; ωp2)
        @test g > 0
        # the root solves D(iγ) = 0 (D is real on the imaginary axis), scaled by the size of its terms
        scale = g^2 + k^2 + ωp2 / γ0^3 + ωp2 * v0^2 * k^2 / (γ0 * g^2)
        @test abs(weibel_dispersion(im * g, k, v0; ωp2)) / scale < 1e-13
        # the biquadratic's root in the plain form, in BigFloat where the cancellation costs nothing
        A = big(k)^2 + big(ωp2) * (1 - big(v0)^2)^(3 // 2)
        B = big(ωp2) * big(v0)^2 * big(k)^2 * sqrt(1 - big(v0)^2)
        @test g ≈ Float64(sqrt((sqrt(A^2 + 4B) - A) / 2)) rtol = 1e-13
        # the 2D relation (beams along the collapsed axis, in-plane k) has the same root at the same |k|
        @test weibel_cold_growth_2d(k, v0; ωp2) ≈ g rtol = 1e-14
        @test abs(weibel_dispersion_2d(im * g, k, v0; ωp2)) / scale < 1e-13
        # a real frequency above the light line is no root
        @test weibel_dispersion(sqrt(2 * (k^2 + ωp2)), k, v0; ωp2) > 0
    end
    # at large k the rate saturates at ω_p v₀/√γ₀; it grows with k throughout
    for v0 in (0.1, 0.6)
        @test weibel_cold_growth(1e5, v0) ≈ v0 * (1 - v0^2)^(1 / 4) rtol = 1e-8
        ks = 10 .^ range(-2, 3; length = 40)
        @test issorted(weibel_cold_growth.(ks, v0))
    end
    # without beam speed there is no instability
    @test weibel_cold_growth(1.0, 0.0) == 0
    @test weibel_cold_growth_2d(1.0, 0.0) == 0
    # the Yee ratio: at k h = π in both directions the sines are 1, so the ratio is (h_y/h_x)²
    @test yee_energy_ratio((π / 0.2, π / 0.5), (0.2, 0.5)) ≈ (0.5 / 0.2)^2 rtol = 1e-14
    # it is not symmetric in the cells: swapping both k and h inverts it
    r = yee_energy_ratio((1.3, 0.7), (0.1, 0.3))
    @test yee_energy_ratio((0.7, 1.3), (0.3, 0.1)) ≈ 1 / r rtol = 1e-14
    # the Yee correction of the ratio is (k_yh_y)²/12 − (k_xh_x)²/12 to second order, and vanishes with the cells
    kx, ky = 1.3, 0.7
    for h in (0.1, 0.01)
        ρ = yee_energy_ratio((kx, ky), (h, 2h)) / (kx / ky)^2
        @test ρ - 1 ≈ ((ky * 2h)^2 - (kx * h)^2) / 12 rtol = 0.05
    end
    @test yee_energy_ratio((kx, ky), (1e-6, 1e-6)) ≈ (kx / ky)^2 rtol = 1e-10
end
