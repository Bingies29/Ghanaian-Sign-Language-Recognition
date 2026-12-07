# 08_device: the Raspberry Pi 5 part of the study

Read Appendix B: Device Build and Field Test Guide first. It holds the plan, the life cycle and the method.

- `PHASE` holds alpha, beta or measure. The device lead changes it at each gate. Only measure rows reach results.
- `device_app/` capture, session app, 54-point mapping, logs with phase tags and health, and the builder of ghsl_live.npz.
- `services/` the unit that starts the app at power-on.
- `records/` parts list, requirements-to-tests, data dictionary, local data use register, defect log, build log, versions, daily field check.

Never invent, edit or top up a device log row. A wrong row stays, with a note in the defect log.
