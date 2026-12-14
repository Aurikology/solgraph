# Example: a docs question, answered live

Captured 2026-12-14, unedited. `python -m solgraph ask "..."` with `gemini-3.5-flash`, the agent's docs tool searching the pgvector index (`bge-base-en-v1.5`, 1,217 chunks of solana.com/docs). The first line is the CLI's status line.

**Question:** How do I pay extra so my transaction lands faster when the network is busy, and how is that fee worked out?

**Answer:**

    [solgraph] devnet, graph: AgeGraph
To make your transaction land faster when the Solana network is busy, you can pay a **Priority Fee** (also called a prioritization fee). 

---

### Key Terms to Know

* **Lamport**: The smallest unit of SOL ($1 \text{ SOL} = 1,000,000,000 \text{ lamports}$).
* **Micro-lamport**: One millionth of a lamport ($1 \text{ lamport} = 1,000,000 \text{ micro-lamports}$).
* **Compute Unit (CU)**: A measurement of the computational effort (processing power) required to execute your transaction's instructions.

---

### How to Pay Extra (Adding a Priority Fee)

Most Solana wallets (such as Phantom or Solflare) or dApps handle this for you automatically or give you a setting to choose transaction speed (e.g., *Fast*, *Turbo*, or *Custom*). 

Under the hood, adding a priority fee is done by including instructions from Solana's **Compute Budget Program** in your transaction:
1. **`SetComputeUnitPrice`**: Specifies how many micro-lamports you are willing to pay per Compute Unit.
2. **`SetComputeUnitLimit`**: Sets the maximum number of Compute Units your transaction is allowed to use.

---

### How Transaction Fees Are Calculated

Your total transaction fee consists of two main parts:

$$\text{Total Fee} = \text{Base Fee} + \text{Priority Fee}$$

#### 1. Base Fee
* Every transaction pays a base fee calculated per signature.
* The standard base fee is **5,000 lamports** (0.000005 SOL) per signature.

#### 2. Priority Fee Formula
The priority fee is calculated using your requested Compute Unit Limit and the price per Compute Unit:

$$\text{prioritization\_fee} = \left\lceil \frac{\text{compute\_unit\_price} \times \text{compute\_unit\_limit}}{1,000,000} \right\rceil \text{ (in lamports)}$$

> **Important Detail:** The priority fee is charged based on the **requested Compute Unit limit**, *not* the actual amount of compute units consumed when your transaction runs. If you use the default limit (or set it too high), you may pay for unused units. Developers and wallets typically simulate transactions first and set a custom limit to avoid overpaying.

---

### How Validators Pick Which Transactions to Process First

Solana validators use a scheduling algorithm to order transactions waiting in line. The priority score is calculated as:

$$\text{Priority Score} = \frac{\text{reward} \times 1,000,000}{\text{cost} + 1}$$

* **Reward**: The fee earned by the validator (the priority fee plus the non-burned portion of the base fee).
* **Cost**: The estimated Compute Unit cost of executing the transaction.

Transactions with higher priority scores get pulled from the queue and included in a block first.

---

*Sources & Official Documentation:*
* [Solana Docs: Fee Structure](https://solana.com/docs/core/fees/fee-structure)
* [Solana Docs: Compute Budget](https://solana.com/docs/core/fees/compute-budget)
* [Solana Docs: Fees Overview](https://solana.com/docs/core/fees)
