#!/usr/bin/env bun
import yargs from "yargs";
import { hideBin } from "yargs/helpers";
import { Global } from "./global";
import { login, logout, status } from "./cli/auth";
import { chat } from "./cli/chat";

// Initialize global directories
Global.init();

yargs(hideBin(process.argv))
  .scriptName("agent")
  .usage("$0 <command> [options]")
  .command(
    "auth <action>",
    "Manage authentication",
    (yargs) => {
      return yargs.positional("action", {
        describe: "Auth action",
        choices: ["login", "logout", "status"] as const,
        demandOption: true,
      });
    },
    async (argv) => {
      switch (argv.action) {
        case "login":
          await login();
          break;
        case "logout":
          await logout();
          break;
        case "status":
          await status();
          break;
      }
    }
  )
  .command(
    "chat",
    "Start a chat session with Claude",
    () => {},
    async () => {
      await chat();
    }
  )
  .demandCommand(1, "Please specify a command")
  .help()
  .alias("h", "help")
  .version("0.1.0")
  .alias("v", "version")
  .strict()
  .parse();
