Set up Instructions
-------------------

JAVA jdk-11 must be installed on the machine and system PATH must contain full path to:

- [...]/jdk/bin
- [...]/jdk/bin/server

Configuration file 'drefsante_bot.cfg' must be edited with parameters:

temporaryFolder = path to an existing folder where files can be created/deleted
jarPathName = path to the .jar file that contains bot core implementation (and also its own UI interface)

Limitation:
-----------
- Games with same id cannot be run in parallel - but a priori this should not happen;
- Bot has some problems due to issue in Bot Bowl with 'Heated' player - see https://github.com/njustesen/botbowl/issues/240
  (-> in this case, default team set-up of Bot Bowl is used);
- Bot is running much slower than in Java version (and with less functionalities);
