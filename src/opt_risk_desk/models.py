"""Data models.

Conventions
- Money: Decimal dollars. JSON serializes Decimals as strings so they stay exact.
- Prices: Decimal, per share (option premiums included).
- Ratios, probabilities and moves: float fractions (0.25 = 25%, -0.084 = -8.4%).
- Volatility: float decimal (0.30 = 30%); shifts use the same units (0.05 = +5 points).
- Quantities: signed ints. Options in contracts, stock in shares. Long > 0, short < 0.
- Fields named *_loss hold positive dollars; P&L fields are signed.
- Timestamps: timezone-aware. Dates: exchange-local (America/New_York).
- Days: trading days unless a name says otherwise.
"""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    """Every model is immutable and rejects unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


Money = Decimal


Price = Annotated[Decimal, Field(ge=0)]


Fraction = float


class Right(StrEnum):
    CALL = "call"
    PUT = "put"


class ExerciseStyle(StrEnum):
    AMERICAN = "american"
    EUROPEAN = "european"


class OptionContract(Model):
    occ_symbol: str  # e.g. "XYZ   261120P00095000"
    underlying: str
    right: Right
    strike: Price
    expiry: date
    multiplier: int = 100
    exercise: ExerciseStyle = ExerciseStyle.AMERICAN
    adjusted: bool = False  # non-standard deliverable after a corporate action


class StockLeg(Model):
    kind: Literal["stock"] = "stock"
    symbol: str
    quantity: int = Field(..., description="Shares, signed")

    @model_validator(mode="after")
    def _nonzero(self) -> Self:
        if self.quantity == 0:
            raise ValueError("quantity must not be zero")
        return self


class OptionLeg(Model):
    kind: Literal["option"] = "option"
    contract: OptionContract
    quantity: int = Field(..., description="Contracts, signed")

    @model_validator(mode="after")
    def _nonzero(self) -> Self:
        if self.quantity == 0:
            raise ValueError("quantity must not be zero")
        return self


Leg = Annotated[StockLeg | OptionLeg, Field(discriminator="kind")]


class Quote(Model):
    symbol: str
    bid: Price | None
    ask: Price | None
    last: Price | None = None
    bid_size: int | None = None
    ask_size: int | None = None
    as_of: AwareDatetime

    @property
    def mid(self) -> Decimal | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.bid + self.ask) / 2


class VendorGreeks(Model):
    """Greeks as the vendor reports them; used for comparison."""

    delta: float
    gamma: float
    theta: float
    vega: float


class OptionQuote(Model):
    contract: OptionContract
    quote: Quote
    iv: float | None  # vendor implied volatility
    greeks: VendorGreeks | None = None
    open_interest: int | None = None
    volume: int | None = None


class Dividend(Model):
    symbol: str
    ex_date: date
    amount: Money
    status: Literal["declared", "projected"]


class RatePoint(Model):
    years: float = Field(..., gt=0)  # tenor
    rate: float  # continuously compounded


class RateCurve(Model):
    """Risk-free rates by tenor; rates.py interpolates a rate for each expiry."""

    points: list[RatePoint] = Field(..., min_length=1)  # ascending by tenor
    as_of: date | None = None  # the curve's publication date; None for a configured flat rate
    source: str  # e.g. "treasury.gov par yield curve", "flat"

    @model_validator(mode="after")
    def _ascending(self) -> Self:
        tenors = [p.years for p in self.points]
        if tenors != sorted(set(tenors)):
            raise ValueError("rate points must be strictly ascending by tenor")
        return self

    @classmethod
    def flat(cls, rate: float, source: str = "flat") -> "RateCurve":
        return cls(points=[RatePoint(years=1.0, rate=rate)], source=source)


class VolResponse(Model):
    """How an underlying's volatility moves with it (vol.py): points added per SD down,
    taken off per SD up (SDs of the scenario's own move), and the skew steepening beta. The
    defaults are vol.py's; a response outside its shape (down <= 0 or beta < 0) is refused."""

    down: float = 0.025
    up: float = 0.010
    beta: float = 0.0

    @model_validator(mode="after")
    def _in_model(self) -> Self:
        if self.down <= 0 or self.beta < 0:
            raise ValueError(f"vol response outside the model (down must be > 0, beta >= 0): {self!r}")
        return self


VolGroup = Literal[
    "broad ETF",
    "other ETF",
    "stock, vol under 25%",
    "stock, vol 25% to 45%",
    "stock, vol over 45%",
    "stock, vol unknown",
]


VolBasis = Literal["fit", "stale fit", "no fit"]


class VolResponseUsed(Model):
    """The vol response a snapshot is priced under, resolved when the snapshot was
    built, so every view of the snapshot prices it the same way."""

    # One response, or the candidates for a symbol without a current fit: each is priced and
    # the larger loss counts, so a missing fit never makes a trade look safer.
    responses: list[VolResponse] = Field(min_length=1)
    basis: VolBasis
    group: VolGroup
    fitted_on: date | None = None
    note: str  # plain words for the view's data notes


class MarketSnapshot(Model):
    """Everything priced for one underlying at one moment."""

    as_of: AwareDatetime
    underlying: Quote
    options: list[OptionQuote]
    dividends: list[Dividend] = Field(default_factory=list[Dividend])
    rates: RateCurve
    source: str  # vendor name
    # Largest absolute close-to-close move over about five years, for the stress rows;
    # None when the vendor has no history (the stress set then omits that row).
    largest_daily_move: Fraction | None = None
    # One-year close-to-close volatility, annualized; moves a book that holds no options.
    realized_vol: float | None = None
    # How its volatility moves in scenarios; None prices under vol.py's defaults.
    vol_response: VolResponseUsed | None = None


class EventType(StrEnum):
    EARNINGS = "earnings"
    EX_DIVIDEND = "ex_dividend"
    FOMC = "fomc"
    CPI = "cpi"
    JOBS = "jobs"
    EXPIRY = "expiry"
    HOLIDAY = "holiday"
    EARLY_CLOSE = "early_close"
    CUSTOM = "custom"
    HOLDING_EARNINGS = "holding_earnings"  # a large holding's report, on an index fund (Event.holding)


class Holding(Model):
    """One of an index fund's holdings and its share of the fund (0.078 = 7.8%)."""

    symbol: str
    weight: Fraction


class Event(Model):
    id: str
    type: EventType
    event_date: date
    session: Literal["before_open", "after_close", "during", "unknown"] = "unknown"
    status: Literal["confirmed", "estimated"]
    symbol: str | None  # None for market-wide events
    detail: str | None = None  # e.g. dividend amount, a custom note
    source: str
    # On a HOLDING_EARNINGS event: whose report it is and its weight in the fund (`symbol`).
    holding: Holding | None = Field(default=None, exclude_if=lambda v: v is None)


class EventImpact(Model):
    """An event inside a position's life, and what it means for that position."""

    event: Event
    note: str  # plain words, e.g. "Market expects about 8%; a volatility drop costs about $45"
    implied_move: Fraction | None = None


class Bounded(Model):
    kind: Literal["bounded"] = "bounded"
    amount: Money  # exact, positive


class Unbounded(Model):
    kind: Literal["unbounded"] = "unbounded"
    side: Literal["up"] = "up"  # only rising prices are unbounded
    from_price: Price  # where the slope begins
    per_dollar: Money  # dollars lost or gained per $1 move beyond from_price


Amount = Annotated[Bounded | Unbounded, Field(discriminator="kind")]


class MoneyRange(Model):
    """One value under the low, middle and high volatility assumptions."""

    low: Money
    mid: Money
    high: Money


class VolRange(Model):
    low: float
    mid: float
    high: float


class ExitKind(StrEnum):
    PROFIT_TARGET = "profit_target"
    LOSS_EXIT = "loss_exit"
    TIME_EXIT = "time_exit"
    THESIS = "thesis"


class UnderlyingPriceTrigger(Model):
    type: Literal["underlying_price"] = "underlying_price"
    op: Literal["above", "below"]
    level: Price
    on_close: bool = False  # fire only on a daily close, typical for thesis exits


class PnlTrigger(Model):
    type: Literal["pnl"] = "pnl"
    op: Literal["gain_at_least", "loss_at_least"]
    amount: Money
    confirm_quotes: int = 3  # consecutive quotes before firing


class MaxProfitTrigger(Model):
    type: Literal["max_profit_captured"] = "max_profit_captured"
    fraction: Fraction  # 0.5 = half the maximum profit
    confirm_quotes: int = 3


class DaysBeforeExpiryTrigger(Model):
    type: Literal["days_before_expiry"] = "days_before_expiry"
    days: int


class BeforeEventTrigger(Model):
    type: Literal["before_event"] = "before_event"
    event_type: EventType
    days_before: int = 1


Trigger = Annotated[
    UnderlyingPriceTrigger | PnlTrigger | MaxProfitTrigger | DaysBeforeExpiryTrigger | BeforeEventTrigger,
    Field(discriminator="type"),
]


class ExitRule(Model):
    kind: ExitKind
    trigger: Trigger
    note: str | None = None


class ExitPlan(Model):
    rules: list[ExitRule]
    source: Literal["user", "defaults"]


class StrategyName(StrEnum):
    LONG_CALL = "long_call"
    LONG_PUT = "long_put"
    SHORT_CALL = "short_call"
    SHORT_PUT = "short_put"
    CALL_VERTICAL = "call_vertical"
    PUT_VERTICAL = "put_vertical"
    STRADDLE = "straddle"
    STRANGLE = "strangle"
    IRON_CONDOR = "iron_condor"
    IRON_BUTTERFLY = "iron_butterfly"
    COVERED_CALL = "covered_call"
    PROTECTIVE_PUT = "protective_put"
    COLLAR = "collar"
    CALENDAR = "calendar"  # one right and strike on two expiries, opposite sides, same size
    DIAGONAL = "diagonal"  # one right on two expiries and two strikes, opposite sides, same size
    STOCK = "stock"  # shares not paired with any option
    CUSTOM = "custom"


class Strategy(Model):
    name: StrategyName
    direction: Literal["debit", "credit"] | None = None
    underlying: str
    expiry: date | None  # the first (front) expiry; None only for STOCK
    legs: list[Leg]
    covered_shares: int = 0  # shares paired with short calls or long puts
    # The second expiry of a calendar or diagonal (legs on two expiries); None, and left out of
    # dumps, for everything on one expiry.
    later_expiry: date | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _expiry_iff_options(self) -> Self:
        has_options = any(isinstance(leg, OptionLeg) for leg in self.legs)
        if has_options == (self.expiry is None):
            raise ValueError("expiry is required with option legs and must be None without them")
        if self.later_expiry is not None and (self.expiry is None or self.later_expiry <= self.expiry):
            raise ValueError("later_expiry must come after expiry")
        return self


class HeldLeg(Model):
    """One broker position line, before grouping into strategies."""

    account_id: str
    leg: Leg
    avg_price: Price  # per share; option premiums per share too


class Position(Model):
    id: str
    account_id: str
    strategy: Strategy
    opened_at: AwareDatetime | None
    entry_net_premium: Money  # option legs only, all contracts in the position: + credit, - debit
    entry_prices: list[Price]  # per share, aligned with strategy.legs; stock legs carry cost basis
    exit_plan: ExitPlan | None
    status: Literal["open", "closed", "assigned", "expired"]
    grouping: Literal["auto", "ambiguous"]  # ambiguous: more than one grouping fits

    @model_validator(mode="after")
    def _one_price_per_leg(self) -> Self:
        if len(self.entry_prices) != len(self.strategy.legs):
            raise ValueError("entry_prices must have one price per strategy leg")
        return self


class OrderStatus(StrEnum):
    NEW = "new"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class Fill(Model):
    leg_index: int  # index into Order.legs
    quantity: int
    price: Price
    filled_at: AwareDatetime


class Order(Model):
    id: str  # broker order id
    account_id: str
    legs: list[Leg]
    order_type: Literal["limit", "market", "stop", "stop_limit"]
    limit_price: Price | None = None  # net, per share
    price_effect: Literal["debit", "credit"] | None = None
    stop_price: Price | None = None
    time_in_force: Literal["day", "gtc"]
    status: OrderStatus
    fills: list[Fill] = Field(default_factory=list[Fill])
    submitted_at: AwareDatetime


class Horizon(Model):
    trading_days: int  # 5, or to expiry if sooner
    ends_on: date


class ImpliedMove(Model):
    sd_usd: Money  # one standard deviation over the horizon
    sd_fraction: Fraction
    source: Literal["options_prices"] = "options_prices"


class DataQuality(Model):
    quote_age_seconds: float
    widest_spread_fraction: Fraction
    iv_source: Literal["vendor", "solved", "mixed"]
    refused: list[str] = Field(default_factory=list[str])  # what was refused, in plain words
    notes: list[str] = Field(default_factory=list[str])  # how inputs were derived, e.g. a parity spot


class Sensitivities(Model):
    """Dollar change in position value, each a full reprice: the dollar forms of delta, gamma,
    vega and theta."""

    per_1pct_move: Money  # stock up 1% (half the difference between up and down 1%)
    per_vol_point: Money  # every strike's volatility up 1 point
    per_day: Money  # one calendar day passing
    # How much per_1pct_move grows after a further 1% rise (gamma).
    per_1pct_move_change: Money = Decimal(0)
    # Two expiries only: the later expiry's volatility up 1 point, the front's unchanged
    # left out when unset. per_vol_point less this is the front's part.
    per_later_vol_point: Money | None = Field(default=None, exclude_if=lambda v: v is None)


class ScenarioKind(StrEnum):
    GRID = "grid"
    EARNINGS = "earnings"
    STRESS = "stress"
    # Two expiries only: the later legs' volatility drops while the front legs' holds ; counted in the
    # bad week.
    TERM = "term"


class ScenarioFlag(StrEnum):
    SHORT_LEG_ITM = "SHORT_LEG_ITM"
    ASSIGNMENT_RISK_EX_DIV = "ASSIGNMENT_RISK_EX_DIV"
    GAP_PAST_STOP = "GAP_PAST_STOP"


class ScenarioRow(Model):
    id: str  # stable key, e.g. "grid.down_2sd.horizon"
    kind: ScenarioKind
    label: str  # plain words
    spot_move: Fraction
    spot_price: Price
    vol_shift: VolRange
    days_forward: int
    value: MoneyRange
    pnl: MoneyRange  # versus the current mark, or versus entry for a new trade
    odds_beyond: Fraction | None  # risk-neutral; None for stress rows
    flags: list[ScenarioFlag] = Field(default_factory=list[ScenarioFlag])


class StressResult(Model):
    loss: Money
    driver: str  # id of the stress row that produced it
    label: Literal["stress loss, not a maximum"] = "stress loss, not a maximum"


class EarningsView(Model):
    event_id: str
    implied_move: Fraction
    post_event_iv: float
    row_ids: list[str]  # the earnings rows in ScenarioView.rows


class OutcomeKind(StrEnum):
    MAX_GAIN = "max_gain"  # the most it can make
    GAIN = "gain"  # a profit short of the most, or with no cap
    EVEN = "even"  # exactly zero
    LOSS = "loss"  # a loss short of the most it can lose, or with no limit
    MAX_LOSS = "max_loss"  # the most it can lose


class ExpiryOutcome(Model):
    """A stretch of stock prices where the position ends the same way at expiry."""

    kind: OutcomeKind
    low: Price  # 0 for the lowest stretch
    high: Price | None  # None for the top stretch, which has no upper end
    odds: Fraction  # risk-neutral chance the stock ends inside the stretch at expiry


class Curve(Model):
    # "expiry" is the payoff at expiry; on a two-expiry view it is the front expiry's close with
    # the later legs priced by the model (FrontExpiryView.mid): an estimate, not a payoff.
    label: Literal["today", "horizon_end", "expiry", "exit_date"]
    on: date
    pnl: list[Money]  # aligned with ScenarioView.price_grid


class ExitLevel(Model):
    kind: ExitKind
    price: Price


class ExitDateView(Model):
    """What the position could be worth if closed on the exit plan's time exit: -2 to +2 SD of
    the lognormal move implied to that day (an earnings report before it included), at that
    day's close, under low, mid and high volatility. The date is the exit plan's."""

    on: date
    trading_days: int  # from today to the exit day
    implied_move: ImpliedMove  # one SD to the exit day
    rows: list[ScenarioRow]  # ids "exit.<move>", P&L as in the grid rows
    worst: Money  # the lowest P&L across the rows, signed
    best: Money  # the highest
    curve: Curve  # label "exit_date", aligned with ScenarioView.price_grid
    # The earnings report before the exit day whose move and volatility drop the rows include.
    earnings_event_id: str | None = None


class FrontExpiryView(Model):
    """A two-expiry position at its front expiry's close (calendars and diagonals): the front legs
    at their payoff, the later legs priced by the model, so every number here is an estimate that
    depends on the later legs' volatility then. Three curves over ScenarioView.price_grid: that
    volatility as now, `vol_points` lower and `vol_points` higher (the grid's own response for a
    2 SD move, never a number picked for the trade). The max loss stays
    model-free (payoff.py)."""

    on: date  # the front expiry
    later: date  # the later expiry
    vol_points: float  # decimal, e.g. 0.05 = 5 points
    low: list[Money]  # P&L with the later legs' volatility `vol_points` lower
    mid: list[Money]  # as now
    high: list[Money]  # `vol_points` higher
    breakevens: list[Price]  # where the mid curve crosses zero, ascending
    best: Money  # the mid curve's highest P&L on the grid
    best_at: Price  # the grid price where it is


class Methodology(Model):
    pricing_model: str
    vol_assumptions: str
    scenario_definitions: str
    odds_basis: Literal["risk_neutral"] = "risk_neutral"
    disclosure: str  # hypothetical-results language required for probability displays


class BreakEvenMove(Model):
    """The daily move, either way, at which one trading day's time passing and that day's move
    cancel, by full reprice with volatility unchanged (scenarios._bet_view). Today, near the
    current price: it changes as the stock and time move."""

    # Per trading day, as a fraction; None when no move up to MAX_BREAK_EVEN_MOVE cancels the day.
    daily_move: Fraction | None
    annualized: float | None  # daily_move x sqrt(252), as realized volatility
    # Which daily moves gain: "smaller" for a trade that sells movement (time passing pays it),
    # "larger" for one that buys it; None when the day's time value is zero.
    gains_when: Literal["smaller", "larger"] | None
    # A trading day passing with no move: a calendar day's decay x 365/252, so a weekend counts.
    per_trading_day: Money


class HoldEffects(Model):
    """What moves the position over the hold (to the exit plan's time exit, else the scenario
    horizon), each a full reprice at the hold's end against no move there."""

    trading_days: int
    ends_on: date
    basis: Literal["time_exit", "horizon"]
    move: Fraction  # one SD over the hold
    movement: Money  # the average of +1 SD and -1 SD, volatility unchanged, minus no move
    time: Money  # no move at the hold's end, minus now
    vol_points: float  # the volatility change compared: what the scenarios pair with a 1 SD drop
    volatility: Money  # no move, volatility up vol_points, minus volatility unchanged
    driver: Literal["movement", "volatility"]  # the larger of the two, in dollars
    # An earnings report before the hold's end: its implied move is in `move` and every point is
    # priced after its volatility drop (`earnings_drop`, vol points, <= 0), as the exit-date view.
    earnings_event_id: str | None = None
    earnings_drop: float = 0.0


class SideLean(Model):
    """One side of a trade with a spread on each side: its dollars per 1% rise, its legs alone."""

    right: Right
    per_1pct_move: Money


class LegVol(Model):
    occ_symbol: str
    right: Right
    strike: Price
    quantity: int
    vol: float  # the solved volatility at this strike
    # The leg's expiry, set only on a two-expiry view (left out of dumps otherwise).
    expiry: date | None = Field(default=None, exclude_if=lambda v: v is None)


class BetView(Model):
    """The numbers behind what a trade is a bet on: break-even move, hold effects, each side's
    lean and each leg's volatility."""

    spot: Price  # the price these are measured near (the parity spot when the stock quote is stale)
    break_even: BreakEvenMove | None  # None when a trading day from now is past expiry
    hold: HoldEffects
    sides: list[SideLean] = Field(default_factory=list[SideLean])  # calls, then puts; empty unless both
    atm_vol: float
    leg_vols: list[LegVol] = Field(default_factory=list[LegVol])


class ScenarioView(Model):
    # Context
    as_of: AwareDatetime
    underlying: Quote
    strategy: Strategy
    horizon: Horizon
    implied_move: ImpliedMove
    events: list[EventImpact]
    data_quality: DataQuality
    # Already-held shares included in every number below because the trade's short calls claim
    # them as cover (incremental.py); 0 for a trade on its own and for held positions. The
    # breakevens, max loss and rows then describe trade plus these shares, valued from the spot.
    held_shares: int = 0
    # Model-free
    max_loss: Amount
    max_gain: Amount
    breakevens: list[Price]
    net_premium: Money  # + credit, - debit
    entry_cost: Money  # estimated bid-ask cost to enter and exit
    margin: Money | None  # capital tied up, never risk
    # Current
    mark: Money
    liquidation_value: Money
    unrealized_pnl: Money | None
    sensitivities: Sensitivities
    # Scenarios
    rows: list[ScenarioRow]
    bad_week_loss: MoneyRange
    stress_loss: StressResult | None
    earnings: EarningsView | None
    # Outcomes if held to expiry, low to high price: model-free stretches with risk-neutral
    # odds.Empty when the odds can't be taken (expired).
    expiry_outcomes: list[ExpiryOutcome] = Field(default_factory=list[ExpiryOutcome])
    # Time view
    price_grid: list[Price]
    curves: list[Curve]
    exit_levels: list[ExitLevel]
    # The exit plan's time exit, if it has one still ahead; None otherwise.
    exit_date: ExitDateView | None = None
    # What the trade is a bet on: filled for new trades and for `position_view(bet=True)`; None
    # otherwise. Left out of dumps while unset.
    bet: BetView | None = Field(default=None, exclude_if=lambda v: v is None)
    # A calendar or diagonal at its front expiry (estimates); None, and left out of dumps, for a
    # position on one expiry.
    front_expiry: FrontExpiryView | None = Field(default=None, exclude_if=lambda v: v is None)
    # Labels
    methodology: Methodology


class Expectation(Model):
    """What the trader expects, in two choices beside the thesis's own words."""

    direction: Literal["up", "down", "neither"] | None = None
    about: Literal["price", "vol_falls", "vol_rises", "stays_quiet", "moves_big"] | None = None


class TradeSpec(Model):
    account_id: str
    legs: list[Leg]  # option legs, plus a stock leg for buy-writes
    order_type: Literal["limit", "market"] = "limit"
    limit_price: Price | None = None  # net, per share
    price_effect: Literal["debit", "credit"] | None = None
    time_in_force: Literal["day", "gtc"] = "day"
    exit_plan: ExitPlan | None = None
    thesis: str | None = None  # what would prove the trade wrong, in the trader's words
    # Left out of dumps while unset.
    expects: Expectation | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _limit_needs_price(self) -> Self:
        if self.order_type == "limit" and (self.limit_price is None or self.price_effect is None):
            raise ValueError("limit orders need limit_price and price_effect")
        if not any(isinstance(leg, OptionLeg) for leg in self.legs):
            raise ValueError("a trade needs at least one option leg; stock-only trades are not handled")
        return self


class ClosingImpact(Model):
    """A trade against held legs, measured on the positions it touches before and after.

    Max loss is exact: the worst case at expiry, counting what the trade pays or receives. A
    trade that leaves nothing open leaves $0 at risk. For a limit order that only closes,
    `max_loss_after` is measured from the mids and what its limit gives up against them is in
    `realized_at_limit` beside `realized`, never in both.
    Bad-week and stress loss come from the account roll-up of the legs at the mids. Bad-week
    is None only when the legs couldn't be priced. Stress is also None when the legs carry no
    unlimited or stock-to-zero risk (as for any position), and $0 when nothing is left."""

    position_ids: list[str]  # the held positions the trade touches
    max_loss_before: Amount
    max_loss_after: Amount
    bad_week_before: Money | None
    bad_week_after: Money | None
    stress_before: Money | None
    stress_after: Money | None
    # No figure rises and nothing new opens.
    reduces_risk: bool
    # What closing the held legs makes (+) or loses (-) against their entry prices, with the
    # closed legs valued at their mids now; None when a closed leg has no two-sided quote.
    realized: Money | None = None
    # The same at the order's limit: what the trade realizes if it fills at its limit. Only for
    # a limit order that opens nothing (on a roll the limit also pays for the new legs).
    realized_at_limit: Money | None = Field(default=None, exclude_if=lambda v: v is None)
    # The trade closes held legs and opens others: a roll, out in time or to new strikes.
    rolls: bool = False


class ScenarioInputs(Model):
    """What a trade's scenario view is built from."""

    trade: TradeSpec
    market: list[MarketSnapshot]  # one per underlying involved
    events: list[Event]
    now: AwareDatetime
    default_exit_plan: ExitPlan | None = None  # used when the trade carries no exit plan
