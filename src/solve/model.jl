struct AffineGridMap{T}
    lower::T
    upper::T
end

span(grid::AffineGridMap) = grid.upper - grid.lower
(grid::AffineGridMap)(z) = iszero(z) ? grid.lower : isone(z) ? grid.upper : grid.lower + span(grid) * z
normalise(x, grid::AffineGridMap) = (x - grid.lower) / span(grid)

"Model interface parameterised by household and production types."
abstract type AbstractModel{H <: AbstractHousehold, F <: AbstractFirm, E <: AbstractEnergyAggregate} end

"General-equilibrium model with household, production, energy, banking and belief objects."
struct GeneralEquilibriumModel{H <: AbstractHousehold, F <: AbstractFirm, E <: AbstractEnergyAggregate, D, CN, C, B, S, G} <: AbstractModel{H, F, E}
    household::H
    firm::F
    energy::E
    dirty::D
    clean::CN
    climate::C
    bank::B
    signal::S
    government::G
end

"Select the climate formulation through model dispatch."
const FlowModel = GeneralEquilibriumModel{H, F, E, D, CN, C} where {H, F, E, D, CN, C <: Climate}
const CumulativeModel = GeneralEquilibriumModel{H, F, E, D, CN, C} where {H, F, E, D, CN, C <: CumulativeClimate}

"Input ratio implied by the composite-energy price equation."
inputratio(p, x, model::AbstractModel{<:AbstractHousehold, <:CESFirm}) = inputratio(p, x, model.household, model.firm)

"Labour implied by a given energy price and CES input ratio, before credit clearing."
pricelabour(z, p, model::AbstractModel{<:AbstractHousehold, <:CESFirm}) = ((1 - model.firm.α) * p * z^(1 - model.firm.ρ) / (model.firm.α * model.household.ν))^inv(inversefrisch(model.household))

pricelabour(z, p, model::AbstractModel{<:LinearHousehold, <:CESFirm}) = (1 - model.firm.α) * p * z^(1 - model.firm.ρ) / (model.firm.α * model.household.ν)

GeneralEquilibriumModel(calibration::Calibration) = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration))

function GeneralEquilibriumModel(calibration::Calibration, energy::AbstractEnergyAggregate)
    GeneralEquilibriumModel(calibration, energy, Climate(calibration))
end

function GeneralEquilibriumModel(calibration::Calibration, energy::AbstractEnergyAggregate, climate::AbstractClimate)
    household = Household(calibration)
    firm = CESFirm(calibration)
    dirty = DirtyEnergy(calibration)
    clean = CleanEnergy(calibration)
    bank = Bank(calibration)
    signal = Signal(calibration)
    government = Government(calibration)
    GeneralEquilibriumModel(household, firm, energy, dirty, clean, climate, bank, signal, government)
end
