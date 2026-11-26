//! A client per cell: each module's `part`, `act!`'s `Ui`, `SOURCE` (set by the
//! launcher), `HANDLE` and `use_live`. A view names the cell it reads
//! (`pool::part(|p| &p.models)`) and takes the `Ui` of the one it calls.

pub mod pool {
    aio::client!(crate::pool::Pool, pool);
}

pub mod broker {
    aio::client!(crate::broker::Broker, broker);
}

pub mod remote {
    aio::client!(crate::remote::Remote, remote);
}
