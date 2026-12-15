macro_rules! special {
    ($next:ident $($rest:tt)*) => { $next! { $($rest)* {
        special {
            Erf "erf" Direct unit;
            Erfc "erfc" Direct unit;
            Erfinv "erfinv" Direct unit;
            Gamma "gamma" Direct unit;
            Lgamma "lgamma" Direct unit;
            Digamma "digamma" Direct unit;
            LogNdtr "log_ndtr" Direct unit;
            PositiveLgamma "positive_lgamma" Internal unit;
            LogNdtrSlope "log_ndtr_slope" Internal unit;
            LogNdtrRemainder "log_ndtr_remainder" Internal unit;
            Polygamma "polygamma" Direct param;
            Betainc "betainc" Direct param;
            Zeta "zeta" Direct param;
            BesselJn "bessel_jn" Direct param;
            BesselYn "bessel_yn" Direct param;
            BetaDensity "beta_density" Internal param;
        }
    } } };
}
