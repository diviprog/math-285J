# SSH Access to the Hoffman2 Cluster

This note documents how to connect to UCLA's Hoffman2 cluster from this
machine, including the key-based setup that lets Codex use the cluster without
an interactive password prompt.

## Host

Hoffman2's SSH entry point is:

```bash
hoffman2.idre.ucla.edu
```

The basic manual login command is:

```bash
ssh dmishra@hoffman2.idre.ucla.edu
```

Use the Hoffman2 login password for this account. This may be different from a
UCLA Logon password or UC Grid Portal password.

## Local SSH Alias

Add this host entry to `~/.ssh/config`:

```sshconfig
Host hoffman2
  HostName hoffman2.idre.ucla.edu
  User dmishra
  IdentityFile ~/.ssh/id_ed25519_hoffman2
  IdentitiesOnly yes
  ServerAliveInterval 30
  ServerAliveCountMax 5
```

After this is configured, connect with:

```bash
ssh hoffman2
```

## Key-Based Login

Codex cannot reliably type into an interactive SSH password prompt in the app,
so use key-based authentication.

Create a dedicated key on the local machine:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_hoffman2 -N '' -C hoffman2-codex
```

Install the public key on Hoffman2 from a normal terminal:

```bash
ssh-copy-id -i ~/.ssh/id_ed25519_hoffman2.pub dmishra@hoffman2.idre.ucla.edu
```

If `ssh-copy-id` is unavailable, print the public key:

```bash
cat ~/.ssh/id_ed25519_hoffman2.pub
```

Then log in manually:

```bash
ssh dmishra@hoffman2.idre.ucla.edu
```

Append the public key to `~/.ssh/authorized_keys` on Hoffman2:

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
nano ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

Do not paste private keys or passwords into chat.

## Verifying Access

Test the alias:

```bash
ssh hoffman2
```

A successful connection should land in the Hoffman2 home directory:

```text
whoami   -> dmishra
hostname -> login1, login2, login3, or login4
pwd      -> /u/home/d/dmishra
```

The exact login node may vary.

## Working on Hoffman2

Hoffman2 login nodes are for light interactive work: editing files, checking
the environment, staging data, and submitting jobs. Do not run CPU-heavy,
memory-heavy, or long-running experiments directly on a login node.

Use scheduler commands or an interactive compute-node session for substantial
work. For an interactive shell on a compute node, Hoffman2's login banner
recommends `qrsh`.

## Codex Usage

Once the key is installed and the alias works, Codex can connect with:

```bash
ssh hoffman2
```

Network access may still require approval in the Codex app. After approval,
Codex should be able to run non-interactive commands such as:

```bash
ssh hoffman2 'whoami && hostname && pwd'
```
