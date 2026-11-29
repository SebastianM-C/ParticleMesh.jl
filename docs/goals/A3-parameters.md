# A3. How parameters enter the simulation

Density and profile parameters through particle weights, not through particle positions (weights are smooth in the parameters, sampling is not). Laser parameters through the antenna source. Focus position and chirp through the antenna phase. This fixes the tangent seeding and must hold in every injection path, including the moving-window refill. A species' charge and mass are fixed: they are never differentiated.
